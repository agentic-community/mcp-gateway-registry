"""Tests that ``agent-register --config`` sends the fields of the config file.

The command keeps only the keys it knows. ``allowed_groups`` was not among them, so
the registry rejected every group-restricted agent. The camelCase keys of an A2A
agent card (``securitySchemes``, ``defaultInputModes``, ...) were dropped too, and
the agent was registered without them.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from registry.schemas.agent_models import AgentRegistrationRequest

# registry_management.py lives under api/ and imports sibling modules by name.
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "api"))

import registry_management  # noqa: E402


def _run_agent_register(config_file: Path):
    """Run agent-register and return the agent handed to the client."""
    client = MagicMock()
    client.register_agent.return_value = SimpleNamespace(
        message="ok",
        agent=SimpleNamespace(name="a", path="/a", url="u", num_skills=0, is_enabled=False),
    )
    args = SimpleNamespace(config=str(config_file), skip_duplicate_check=True)
    with patch.object(registry_management, "_create_client", return_value=client):
        assert registry_management.cmd_agent_register(args) == 0
    return client.register_agent.call_args[0][0]


def _register(config_file: Path) -> AgentRegistrationRequest:
    """Run agent-register and read the sent body the way the registry does."""
    agent = _run_agent_register(config_file)
    return AgentRegistrationRequest(
        **agent.model_dump(mode="json", exclude_none=True, by_alias=True)
    )


def _write_config(tmp_path: Path, **extra) -> Path:
    config = {
        "name": "Salary Calculator",
        "description": "HR agent",
        "url": "https://hr.example.com/agent",
        "path": "/salary-calculator",
        "version": "1.0.0",
        "supported_protocol": "a2a",
        **extra,
    }
    config_file = tmp_path / "agent.json"
    config_file.write_text(json.dumps(config))
    return config_file


@pytest.mark.parametrize("key", ["allowed_groups", "allowedGroups"])
def test_group_restricted_agent_keeps_its_groups(tmp_path, key):
    config_file = _write_config(tmp_path, visibility="group-restricted", **{key: ["hr-team"]})

    request = _register(config_file)

    assert request.visibility == "group-restricted"
    assert request.allowed_groups == ["hr-team"]


def test_agent_card_keys_in_camel_case_are_sent():
    request = _register(_REPO_ROOT / "cli/examples/geospatial_route_planner_agent.json")

    assert request.default_input_modes == ["application/json", "text/plain"]
    assert request.default_output_modes == ["application/json", "image/png"]
    assert request.security_schemes["google"]["type"] == "openIdConnect"


def test_snake_case_keys_are_still_sent(tmp_path):
    config_file = _write_config(
        tmp_path,
        default_input_modes=["application/json"],
        security_schemes={"key": {"type": "api_key", "in": "header", "name": "X-Key"}},
        trust_level="verified",
    )

    request = _register(config_file)

    assert request.default_input_modes == ["application/json"]
    assert request.security_schemes["key"]["type"] == "apiKey"
    assert request.trust_level == "verified"


def test_server_managed_keys_are_still_left_out(tmp_path):
    config_file = _write_config(tmp_path, isEnabled=True, numStars=5)

    agent = _run_agent_register(config_file)

    assert agent.is_enabled is False
    assert agent.num_stars == 0


def test_agent_update_sends_the_same_fields(tmp_path):
    config_file = _write_config(
        tmp_path,
        visibility="group-restricted",
        allowedGroups=["hr-team"],
        defaultInputModes=["application/json"],
        securitySchemes={"google": {"type": "openIdConnect", "openIdConnectUrl": "https://x"}},
    )
    client = MagicMock()
    args = SimpleNamespace(config=str(config_file), path="/salary-calculator")
    with patch.object(registry_management, "_create_client", return_value=client):
        assert registry_management.cmd_agent_update(args) == 0
    agent = client.update_agent.call_args[0][1]

    request = AgentRegistrationRequest(**agent.model_dump(exclude_none=True, by_alias=True))

    assert request.allowed_groups == ["hr-team"]
    assert request.default_input_modes == ["application/json"]
    assert request.security_schemes["google"]["type"] == "openIdConnect"
