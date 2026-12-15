"""Tests for auth_server/mcp_private_results.py (MCP Skills extension, issue #1989)."""

import json

import pytest

from auth_server.mcp_private_results import (
    mark_results_private,
    should_mark_private,
)


def _reply(
    cache_scope: str | None,
) -> dict:
    result = {"skills": [], "resultType": "complete"}
    if cache_scope is not None:
        result["cacheScope"] = cache_scope
    return {"jsonrpc": "2.0", "id": 1, "result": result}


@pytest.mark.unit
class TestShouldMarkPrivate:
    @pytest.mark.parametrize("method", ["skills/list", "skills/get"])
    def test_skills_methods(self, method):
        assert should_mark_private(method, 200)

    @pytest.mark.parametrize(
        "method,status", [("tools/list", 200), ("skills/list", 403), (None, 200)]
    )
    def test_other_cases(self, method, status):
        assert not should_mark_private(method, status)


@pytest.mark.unit
class TestMarkResultsPrivate:
    def test_public_json_becomes_private(self):
        body = json.dumps(_reply("public")).encode()
        assert json.loads(mark_results_private(body, False))["result"]["cacheScope"] == "private"

    def test_public_sse_becomes_private(self):
        body = f"event: message\ndata: {json.dumps(_reply('public'))}\n\n".encode()
        out = mark_results_private(body, True).decode()
        data = json.loads(out.split("data: ", 1)[1].split("\n", 1)[0])
        assert data["result"]["cacheScope"] == "private"
        assert out.startswith("event: message\n")

    def test_sse_preserves_crlf_line_endings(self):
        """A CRLF upstream gets CRLF back on the rewritten data line, not a mix."""
        body = f"event: message\r\ndata: {json.dumps(_reply('public'))}\r\n\r\n".encode()
        out = mark_results_private(body, True).decode()
        assert "\n" not in out.replace("\r\n", "")
        data = json.loads(out.split("\r\n")[1][len("data: ") :])
        assert data["result"]["cacheScope"] == "private"

    @pytest.mark.parametrize("scope", ["private", None])
    def test_unchanged_when_already_private_or_absent(self, scope):
        body = json.dumps(_reply(scope)).encode()
        assert mark_results_private(body, False) == body

    def test_unreadable_body_passes_through(self):
        assert mark_results_private(b"\xff not json", False) == b"\xff not json"
