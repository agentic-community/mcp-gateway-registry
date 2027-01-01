"""Tests for the Connections MCP App wiring, connections.py and caller_auth.py.

The tool behavior (registry calls, status mapping, disconnect refusals) is
tested in tests/unit/servers/mcpgw/test_connections.py with fastmcp stubbed.
These tests need the real fastmcp: they check what a host sees in tools/list,
resources/read, and tools/call.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import caller_auth
import connections
import pytest

MCPGW_DIR = Path(__file__).resolve().parents[1]

# Lists the tools, reads the App, and invokes both tools through an in-memory
# FastMCP client against a simulated registry, printing what a host receives.
WIRING_SCRIPT: str = """
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastmcp import Client


async def main():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({
            "method": request.method,
            "path": request.url.path,
            "x_auth": request.headers.get("x-authorization"),
            "auth": request.headers.get("authorization"),
        })
        if request.method == "GET" and request.url.path == "/api/egress-auth/available-servers":
            return httpx.Response(200, json=[
                {
                    "server_path": "/slack",
                    "server_name": "Slack",
                    "provider": "slack",
                    "egress_auth_mode": "oauth_user",
                    "connect_url": "https://gw.example.com/oauth2/egress/connect?server=%2Fslack",
                }
            ])
        if request.method == "GET" and request.url.path == "/api/egress-auth/connections":
            return httpx.Response(200, json=[])
        if request.method == "DELETE" and request.url.path == "/api/egress-auth/connections/slack/slack":
            return httpx.Response(200, json={"status": "revoked"})
        return httpx.Response(404, json={"detail": "not found"})

    fake_request = SimpleNamespace(headers={"x-authorization": "Bearer live-caller-token"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as fake_client:
        with (
            patch.object(server, "shared_async_client", return_value=fake_client),
            patch.object(server, "REGISTRY_URL", "http://registry"),
            patch.object(server, "REGISTRY_API_TOKEN", "service-token"),
            patch.object(
                server,
                "caller_bearer_token",
                side_effect=lambda _ctx: caller_auth.caller_bearer_token(
                    SimpleNamespace(request_context=SimpleNamespace(request=fake_request))
                ),
            ),
        ):
            async with Client(server.mcp) as client:
                tools = {tool.name: tool for tool in await client.list_tools()}
                [content] = await client.read_resource(connections.CONNECTIONS_APP_URI)
                manage_res = await client.call_tool("manage_connections", {})
                disconnect_res = await client.call_tool(
                    "disconnect_connection",
                    {"provider": "slack", "server_path": "/slack"},
                )

    print(json.dumps({
        "manage_ui": (tools["manage_connections"].meta or {}).get("ui"),
        "disconnect_ui": (tools["disconnect_connection"].meta or {}).get("ui"),
        "disconnect_annotations": tools["disconnect_connection"].annotations.model_dump(by_alias=True),
        "mime_type": content.mime_type,
        "html": content.text,
        "manage_structured": manage_res.structured_content,
        "manage_is_error": manage_res.is_error,
        "disconnect_structured": disconnect_res.structured_content,
        "disconnect_is_error": disconnect_res.is_error,
        "seen": seen,
    }))


asyncio.run(main())
"""


def _ctx_with_headers(
    headers: dict[str, str] | None,
):
    """A stand-in fastmcp Context whose request carries ``headers``."""
    request = SimpleNamespace(headers=headers) if headers is not None else None
    return SimpleNamespace(request_context=SimpleNamespace(request=request))


@pytest.fixture(scope="module")
def wiring() -> dict:
    """Import server.py in a fresh interpreter, since it reads env at import."""
    env = {**os.environ}
    env.pop("VIRTUAL_ENV", None)
    result = subprocess.run(  # nosec B603 - fixed interpreter and test-authored code
        [
            sys.executable,
            "-c",
            f"import caller_auth\nimport connections\nimport server\n{WIRING_SCRIPT}",
        ],
        cwd=MCPGW_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestAppWiring:
    """What an MCP Apps host reads from tools/list, resources/read, and tools/call."""

    def test_manage_connections_opens_the_app(self, wiring):
        assert wiring["manage_ui"] == {"resourceUri": "ui://airegistry/connections"}

    def test_disconnect_is_offered_to_the_app_only(self, wiring):
        assert wiring["disconnect_ui"] == {
            "resourceUri": "ui://airegistry/connections",
            "visibility": ["app"],
        }

    def test_disconnect_is_annotated_destructive(self, wiring):
        assert wiring["disconnect_annotations"]["destructiveHint"] is True
        assert wiring["disconnect_annotations"]["readOnlyHint"] is False

    def test_app_is_served_as_an_mcp_app(self, wiring):
        assert wiring["mime_type"] == "text/html;profile=mcp-app"

    def test_app_calls_both_tools(self, wiring):
        assert '"manage_connections"' in wiring["html"]
        assert '"disconnect_connection"' in wiring["html"]

    @pytest.mark.parametrize("external", ["<script src", "<link", "@import", "url("])
    def test_app_loads_nothing_external(self, wiring, external):
        assert external not in wiring["html"]

    def test_tools_call_returns_structured_content_with_caller_headers(self, wiring):
        assert wiring["manage_is_error"] is False
        assert wiring["manage_structured"]["status"] == "success"
        assert wiring["manage_structured"]["connections"][0]["server_path"] == "/slack"
        assert wiring["disconnect_is_error"] is False
        assert wiring["disconnect_structured"] == {
            "provider": "slack",
            "server_path": "/slack",
            "status": "revoked",
        }
        assert len(wiring["seen"]) == 4
        for req in wiring["seen"]:
            assert req["x_auth"] == "Bearer live-caller-token"
            assert req["auth"] is None


class TestDisconnectPath:
    @pytest.mark.parametrize(
        ("provider", "server_path", "expected"),
        [
            (
                "atlassian-rovo",
                "/team/jira",
                "/api/egress-auth/connections/atlassian-rovo/team/jira",
            ),
            ("slack", "/team/service/", "/api/egress-auth/connections/slack/team/service/"),
            ("slack", "/.internal", "/api/egress-auth/connections/slack/.internal"),
            ("slack", "/v1..2", "/api/egress-auth/connections/slack/v1..2"),
        ],
    )
    def test_builds_the_registry_delete_path(self, provider, server_path, expected):
        assert connections.disconnect_path(provider, server_path) == expected

    @pytest.mark.parametrize(
        ("provider", "server_path"),
        [
            ("github", "/a/../b"),
            ("github", "/a/./b"),
            ("github", "/."),
            ("github", "/.."),
            ("github", "/"),
            ("github", "/a%2e%2e"),
            ("github", "/a\n"),
            ("github", "//a"),
            ("github", "/a//b"),
            ("github", "/a//"),
            ("github\n", "/a"),
            ("x" * 65, "/a"),
        ],
    )
    def test_rejects_values_that_could_change_the_route(self, provider, server_path):
        with pytest.raises(ValueError):
            connections.disconnect_path(provider, server_path)


class TestCallerAuth:
    def test_reads_x_authorization_first(self):
        ctx = _ctx_with_headers({"x-authorization": "Bearer user", "authorization": "Bearer other"})

        assert caller_auth.caller_bearer_token(ctx) == "user"

    def test_reads_mixed_case_headers_from_plain_dict(self):
        ctx = _ctx_with_headers({"X-Authorization": "Bearer user"})

        assert caller_auth.caller_bearer_token(ctx) == "user"

    def test_falls_back_to_authorization(self):
        ctx = _ctx_with_headers({"authorization": "Bearer user"})

        assert caller_auth.caller_bearer_token(ctx) == "user"

    @pytest.mark.parametrize("bad_x_auth", ["Basic bad", "   "])
    def test_malformed_or_blank_x_authorization_does_not_fall_back_to_authorization(
        self,
        bad_x_auth,
    ):
        ctx = _ctx_with_headers({"x-authorization": bad_x_auth, "authorization": "Bearer fallback"})

        with pytest.raises(caller_auth.MissingCallerTokenError):
            caller_auth.caller_bearer_token(ctx)

    @pytest.mark.parametrize(
        "headers",
        [
            None,
            {},
            {"authorization": "Basic abc"},
            {"authorization": "Bearer  "},
            {"authorization": "Bearer tok\r\nX-Injected: 1"},
            {"authorization": "Bearer tok with spaces"},
        ],
    )
    def test_missing_or_invalid_token_raises(self, headers):
        with pytest.raises(caller_auth.MissingCallerTokenError):
            caller_auth.caller_bearer_token(_ctx_with_headers(headers))

    def test_headers_carry_the_public_host(self):
        headers = caller_auth.caller_registry_headers("user", "https://gw.example.com:8443")

        assert headers == {
            "X-Authorization": "Bearer user",
            "X-Forwarded-Host": "gw.example.com:8443",
            "X-Forwarded-Proto": "https",
        }

    def test_headers_without_external_url_carry_only_the_token(self):
        assert caller_auth.caller_registry_headers("user", "") == {"X-Authorization": "Bearer user"}
