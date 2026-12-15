"""End-to-end tests for the MCP Skills extension in mcpgw, on real fastmcp.

A fastmcp ``Client`` on protocol 2026-07-28 talks in memory to a FastMCP
server carrying ``RegistrySkillsProvider``. The registry is faked at the HTTP
boundary. ``Client.read_skill`` checks every file's size and SHA-256 and
compares the parsed frontmatter with the listed one, as a host must, so a
passing read proves the registry's listing contract holds.
"""

import asyncio
import json
from unittest.mock import patch

import pytest
import skills_provider
from fastmcp import Client, FastMCP
from fastmcp.skills import SkillsClientExtension
from mcp.shared.exceptions import MCPError
from skills_fakes import (
    FRONTMATTER,
    SCRIPT,
    SKILL_MD,
    FakeRegistry,
)

MODERN: str = "2026-07-28"
SKILLS_EXTENSION_ID: str = "io.modelcontextprotocol/skills"
SKILL_URI: str = "skill://pdf-tools/SKILL.md"
SCRIPT_URI: str = "skill://pdf-tools/scripts/extract.py"


def _server() -> FastMCP:
    """A server like mcpgw with the flag on: one tool plus the skills provider."""
    mcp = FastMCP("AI Registry", list_page_size=100)

    @mcp.tool
    def ping_tool() -> str:
        return "pong"

    mcp.add_provider(
        skills_provider.RegistrySkillsProvider(
            registry_url="http://registry:8080",
            external_url="https://gateway.example.com",
        )
    )
    # As server._register_skills_extension sets it.
    mcp.provider_error_strategy = "raise"
    return mcp


def _run(
    coro,
):
    return asyncio.run(coro)


@pytest.fixture
def registry():
    fake = FakeRegistry()
    with (
        patch.object(skills_provider, "request_with_reconnect", fake.request),
        patch.object(skills_provider, "_bearer_from_request", lambda ctx: "caller-token"),
    ):
        yield fake


def _modern_client(
    mcp: FastMCP,
) -> Client:
    # "auto" probes server/discover, as a real 2026-07-28 client does, so the
    # client learns the server's capabilities and negotiates the modern era.
    return Client(mcp, mode="auto", extensions=[SkillsClientExtension()])


class TestModernClient:
    """A 2026-07-28 client that declares the Skills extension."""

    def test_discover_advertises_skills_and_resources(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                return client.protocol_version, client.server_capabilities

        version, capabilities = _run(go())
        assert version == MODERN
        assert SKILLS_EXTENSION_ID in (capabilities.extensions or {})
        assert capabilities.resources is not None
        assert capabilities.tools is not None

    def test_skills_list_returns_listed_skill(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                return await client.list_skills()

        skills = _run(go())
        assert [skill.uri for skill in skills] == [SKILL_URI]
        assert skills[0].frontmatter.root == FRONTMATTER
        assert {r.uri for r in skills[0].resources} == {SKILL_URI, SCRIPT_URI}
        assert all(r.digest.startswith("sha256:") for r in skills[0].resources)

    def test_read_skill_verifies_bytes_and_frontmatter(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                return await client.read_skill(SKILL_URI)

        skill = _run(go())
        assert skill.files["SKILL.md"] == SKILL_MD
        assert skill.files["scripts/extract.py"] == SCRIPT

    def test_registry_calls_carry_only_the_caller_token(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                await client.read_skill(SKILL_URI)

        _run(go())
        assert registry.requests
        for request in registry.requests:
            assert request["headers"]["X-Authorization"] == "Bearer caller-token"
            assert "Authorization" not in request["headers"]
            assert request["headers"]["X-Forwarded-Host"] == "gateway.example.com"

    def test_content_fetched_by_registry_path(self, registry):
        registry.entries[0]["path"] = "/skills/src/pdf-tools"
        registry.files = {"/skills/src/pdf-tools": registry.files["/skills/pdf-tools"]}

        async def go():
            async with _modern_client(_server()) as client:
                await client.read_skill(SKILL_URI)

        _run(go())
        content_urls = [r["url"] for r in registry.requests if r["url"].endswith("/content")]
        assert content_urls
        assert all(
            url == "http://registry:8080/api/skills/src/pdf-tools/content" for url in content_urls
        )

    def test_changed_bytes_are_refused(self, registry):
        registry.files["/skills/pdf-tools"]["scripts/extract.py"] = b"print('tampered')\n"

        async def go():
            async with _modern_client(_server()) as client:
                await client.read_skill(SKILL_URI)

        with pytest.raises(
            (MCPError, ValueError), match="changed since it was listed|does not match"
        ):
            _run(go())

    def test_unlisted_skill_is_not_readable(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                await client.read_resource("skill://other-skill/SKILL.md")

        with pytest.raises(MCPError):
            _run(go())
        assert not any(r["url"].endswith("/content") for r in registry.requests)

    @pytest.mark.parametrize(
        "uri",
        [
            "skill://pdf-tools/../other/SKILL.md",
            "skill://pdf-tools/%2e%2e/other/SKILL.md",
            "skill://pdf-tools/scripts/not-listed.py",
            "skill://pdf-tool/SKILL.md",
        ],
    )
    def test_crafted_uris_return_nothing(self, registry, uri):
        async def go():
            async with _modern_client(_server()) as client:
                await client.read_resource(uri)

        with pytest.raises(MCPError):
            _run(go())
        assert not any(r["url"].endswith("/content") for r in registry.requests)

    def test_skill_files_stay_out_of_resources_list(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                return await client.list_resources()

        resources = _run(go())
        assert not [r for r in resources if str(r.uri).startswith("skill://")]

    def test_skills_list_result_is_private(self, registry):
        async def go():
            async with _modern_client(_server()) as client:
                return await client.list_skills_mcp()

        result = _run(go())
        dumped = json.loads(result.model_dump_json(by_alias=True))
        assert dumped.get("cacheScope", "private") == "private"
        assert dumped.get("ttlMs", 0) == 0

    def test_registry_failure_is_an_error_not_an_empty_list(self, registry):
        async def failing(*args, **kwargs):
            raise skills_provider.httpx.ConnectError("down")

        async def go():
            async with _modern_client(_server()) as client:
                return await client.list_skills()

        with patch.object(skills_provider, "request_with_reconnect", failing):
            with pytest.raises(MCPError):
                _run(go())


class TestLegacyClient:
    """A handshake-era client sees the server as before."""

    def test_tools_unchanged_and_skills_unavailable(self, registry):
        async def go():
            async with Client(_server(), mode="legacy") as client:
                tools = await client.list_tools()
                try:
                    await client.list_skills()
                except Exception as e:
                    return tools, e
                return tools, None

        tools, error = _run(go())
        assert [tool.name for tool in tools] == ["ping_tool"]
        assert error is not None
