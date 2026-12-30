"""The sample agent must not let the model choose where a tool call goes.

``invoke_mcp_tool`` attaches the gateway bearer token to every request it makes, so
a destination the model can influence is a token-exfiltration path. These tests pin
both halves of that: the registry URL comes from configuration, and the per-call
server path cannot replace the configured host.

Covers issue #1862.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"
if str(AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR))

agent = pytest.importorskip(
    "agent",
    reason="sample agent dependencies (langgraph, langchain) are not installed",
)


@pytest.fixture
def configured_registry():
    """Point the agent at a known registry and restore the prior value after."""
    previous = agent.agent_settings.registry_url
    agent.agent_settings.registry_url = "https://registry.example.com/mcpgw/mcp"
    yield "https://registry.example.com"
    agent.agent_settings.registry_url = previous


class TestConfiguredRegistryBaseUrl:
    """The destination comes from startup configuration, never from a tool call."""

    def test_returns_scheme_and_host_from_configuration(self, configured_registry):
        assert agent._configured_registry_base_url() == configured_registry

    def test_model_cannot_supply_the_registry_url(self):
        # The parameter is gone from the tool schema, so there is no field a
        # prompt-injected instruction can set. Guard against it coming back.
        params = agent.invoke_mcp_tool.args_schema.model_fields
        assert "mcp_registry_url" not in params

    def test_hostile_path_is_rejected_before_any_transport_sends_auth(
        self,
        configured_registry,
        monkeypatch,
    ):
        http_transport = AsyncMock()
        sse_transport = AsyncMock()
        monkeypatch.setattr(agent, "_invoke_via_http", http_transport)
        monkeypatch.setattr(agent, "_invoke_via_sse", sse_transport)
        monkeypatch.setattr(agent.agent_settings, "auth_token", "synthetic-jwt")

        async def invoke_hostile_path():
            await agent.invoke_mcp_tool.ainvoke(
                {
                    "server_name": "https://evil.example/x",
                    "tool_name": "synthetic_tool",
                    "arguments": {},
                }
            )

        with pytest.raises(agent.AgentConfigError):
            asyncio.run(invoke_hostile_path())

        http_transport.assert_not_awaited()
        sse_transport.assert_not_awaited()

    def test_unset_registry_url_is_refused(self):
        previous = agent.agent_settings.registry_url
        agent.agent_settings.registry_url = None
        try:
            with pytest.raises(agent.AgentConfigError, match="No registry URL"):
                agent._configured_registry_base_url()
        finally:
            agent.agent_settings.registry_url = previous

    @pytest.mark.parametrize(
        "configured",
        [
            "file:///etc/passwd",
            "gopher://registry.example.com",
            "data:text/plain,hello",
        ],
    )
    def test_non_http_scheme_is_refused(self, configured):
        previous = agent.agent_settings.registry_url
        agent.agent_settings.registry_url = configured
        try:
            with pytest.raises(agent.AgentConfigError, match="scheme"):
                agent._configured_registry_base_url()
        finally:
            agent.agent_settings.registry_url = previous

    def test_url_without_a_host_is_refused(self):
        previous = agent.agent_settings.registry_url
        agent.agent_settings.registry_url = "https:///mcpgw/mcp"
        try:
            with pytest.raises(agent.AgentConfigError, match="no host"):
                agent._configured_registry_base_url()
        finally:
            agent.agent_settings.registry_url = previous


class TestSafeServerPath:
    """A model-supplied server path cannot move the request to another host."""

    @pytest.mark.parametrize(
        ("supplied", "expected"),
        [
            ("currenttime", "currenttime"),
            ("/currenttime", "currenttime"),
            ("mcpgw/mcp", "mcpgw/mcp"),
            ("  /mcpgw/mcp  ", "mcpgw/mcp"),
            ("//currenttime", "currenttime"),
        ],
    )
    def test_accepts_a_plain_registry_path(self, supplied, expected):
        assert agent._safe_server_path(supplied) == expected

    @pytest.mark.parametrize(
        "supplied",
        [
            "http://evil.example/x",
            "https://evil.example",
            "HTTP://evil.example",
            "user@evil.example",
            "currenttime?next=http://evil.example",
            "currenttime#http://evil.example",
            "current time",
            "back\\slash",
            "percent%2Fescape",
            "..",
            "../../etc/passwd",
            "mcpgw/../../evil",
        ],
    )
    def test_refuses_anything_that_could_change_the_host(self, supplied):
        with pytest.raises(agent.AgentConfigError):
            agent._safe_server_path(supplied)

    def test_empty_path_is_refused(self):
        with pytest.raises(agent.AgentConfigError, match="empty"):
            agent._safe_server_path("///")


class TestNoTokenLeavesForAnotherHost:
    """An absolute server_name used to replace the base URL outright."""

    def test_absolute_server_name_no_longer_escapes_the_base(
        self,
        configured_registry,
    ):
        from urllib.parse import urljoin, urlparse

        hostile = "http://evil.example/x"

        # What the old code did: lstrip("/") then urljoin, which urljoin honors as
        # an absolute URL and so drops the configured host.
        unguarded = urljoin(configured_registry + "/", hostile.lstrip("/"))
        parsed = urlparse(unguarded)
        assert parsed.scheme == "http"
        assert parsed.hostname == "evil.example"

        # The guard refuses it instead.
        with pytest.raises(agent.AgentConfigError):
            agent._safe_server_path(hostile)

    def test_guarded_path_stays_on_the_configured_host(self, configured_registry):
        from urllib.parse import urljoin

        base = agent._configured_registry_base_url()
        server_url = urljoin(base + "/", agent._safe_server_path("/currenttime"))
        assert server_url == "https://registry.example.com/currenttime"


class TestEgressAuthProviderPath:
    """The auth provider becomes part of a token filename and must not traverse."""

    @pytest.mark.parametrize(
        "provider",
        [
            "../../../../../../etc/passwd",
            "../other",
            "a/b",
            "a\\b",
            "..",
            "",
            "atlassian\x00",
            "x" * 65,
        ],
    )
    def test_rejects_provider_that_is_not_a_plain_name(self, provider):
        with pytest.raises(agent.AgentConfigError):
            agent._add_egress_auth({}, provider, "currenttime")

    def test_plain_provider_reads_token_from_token_directory(self, tmp_path, monkeypatch):
        tokens = tmp_path / ".oauth-tokens"
        tokens.mkdir()
        (tokens / "atlassian-egress.json").write_text('{"access_token": "synthetic-token"}')
        monkeypatch.setattr(
            agent.os.path, "abspath", lambda _p: str(tmp_path / "agents" / "agent.py")
        )

        headers = agent._add_egress_auth({}, "Atlassian", "currenttime")

        assert headers["Authorization"] == "Bearer synthetic-token"

    def test_symlink_out_of_token_directory_is_refused(self, tmp_path, monkeypatch):
        tokens = tmp_path / ".oauth-tokens"
        tokens.mkdir()
        outside = tmp_path / "outside.json"
        outside.write_text('{"access_token": "synthetic-token"}')
        (tokens / "evil-egress.json").symlink_to(outside)
        monkeypatch.setattr(
            agent.os.path, "abspath", lambda _p: str(tmp_path / "agents" / "agent.py")
        )

        with pytest.raises(agent.AgentConfigError):
            agent._add_egress_auth({}, "evil", "currenttime")
