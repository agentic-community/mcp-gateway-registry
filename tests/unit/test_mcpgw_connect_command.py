"""The `claude mcp add` command mcpgw gives agents (servers/mcpgw/connect_command.py).

With an IdP that has no anonymous DCR, the command must carry the operator's
public client id (and callback port) like the registry's Connect dialog does, or
Claude Code tries DCR and the IdP refuses it.
"""

import importlib.util
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[2] / "servers" / "mcpgw" / "connect_command.py"
_spec = importlib.util.spec_from_file_location("mcpgw_connect_command", _MODULE_PATH)
connect_command = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(connect_command)

DEFAULT_COMMAND = "claude mcp add --transport http --scope user <server-name> <endpoint_url>"


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv("IDE_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("IDE_OAUTH_CALLBACK_PORT", raising=False)


def test_unset_keeps_the_dcr_command():
    assert connect_command.claude_code_add_command_from_env() == DEFAULT_COMMAND


def test_client_id_and_callback_port_are_added(monkeypatch):
    monkeypatch.setenv("IDE_OAUTH_CLIENT_ID", "my-ide-client")
    monkeypatch.setenv("IDE_OAUTH_CALLBACK_PORT", "8765")
    assert connect_command.claude_code_add_command_from_env() == (
        "claude mcp add --transport http --scope user --client-id my-ide-client "
        "--callback-port 8765 <server-name> <endpoint_url>"
    )


def test_client_id_without_port(monkeypatch):
    monkeypatch.setenv("IDE_OAUTH_CLIENT_ID", "my-ide-client")
    monkeypatch.setenv("IDE_OAUTH_CALLBACK_PORT", "0")
    assert connect_command.claude_code_add_command_from_env() == (
        "claude mcp add --transport http --scope user --client-id my-ide-client "
        "<server-name> <endpoint_url>"
    )


def test_port_without_client_id_is_ignored(monkeypatch):
    monkeypatch.setenv("IDE_OAUTH_CALLBACK_PORT", "8765")
    assert connect_command.claude_code_add_command_from_env() == DEFAULT_COMMAND


@pytest.mark.parametrize(
    "client_id",
    ["abc; rm -rf ~", "a b", "$(id)", "x`id`", "a\nb", "x" * 257],
)
def test_unsafe_client_id_is_dropped(monkeypatch, client_id):
    monkeypatch.setenv("IDE_OAUTH_CLIENT_ID", client_id)
    assert connect_command.claude_code_add_command_from_env() == DEFAULT_COMMAND


@pytest.mark.parametrize("client_id", ["api://1234-abcd", "0oa1b2c3d4", "client.name@tenant"])
def test_realistic_client_ids_are_kept(monkeypatch, client_id):
    monkeypatch.setenv("IDE_OAUTH_CLIENT_ID", client_id)
    assert f"--client-id {client_id} " in connect_command.claude_code_add_command_from_env()


@pytest.mark.parametrize("port", ["abc", "-1", "70000"])
def test_bad_callback_port_is_dropped(monkeypatch, port):
    monkeypatch.setenv("IDE_OAUTH_CLIENT_ID", "my-ide-client")
    monkeypatch.setenv("IDE_OAUTH_CALLBACK_PORT", port)
    assert "--callback-port" not in connect_command.claude_code_add_command_from_env()
