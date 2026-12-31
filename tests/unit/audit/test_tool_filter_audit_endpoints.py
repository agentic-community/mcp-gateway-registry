"""Every endpoint label the tool filter is given must be a valid audit endpoint.

ToolFilterAuditEvent.endpoint is a Literal. The tool filter emits the event on
a best-effort basis and swallows the validation error a missing label raises,
so a label that is not listed silently loses that endpoint's prune events.
"""

import re
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pytest

from registry.audit.events import ToolFilterAuditEvent
from registry.auth.tool_filter import filter_tools_for_user

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
SOURCE_DIRS: tuple[str, ...] = ("registry", "auth_server", "servers")
ENDPOINT_LABEL_PATTERN: re.Pattern[str] = re.compile(r'\bendpoint="([a-z_]+)"')
# Directories under SOURCE_DIRS that hold installed dependencies, not shipped
# source: a server's local virtualenv carries third-party code with its own
# endpoint="..." keywords (authlib uses endpoint="token").
NON_SOURCE_DIR_NAMES: frozenset[str] = frozenset(
    {".venv", "venv", "site-packages", "node_modules", "__pycache__"}
)


def _is_shipped_source(
    path: Path,
) -> bool:
    """Return True unless the file sits inside a dependency directory."""
    return not NON_SOURCE_DIR_NAMES.intersection(path.parts)


def _accepted_endpoints() -> set[str]:
    return set(get_args(ToolFilterAuditEvent.model_fields["endpoint"].annotation))


def _labels_in_source() -> set[str]:
    """Every endpoint="..." keyword literal in the shipped Python source.

    The tool filter is the only caller that passes endpoint as a string
    literal today. If another one appears, list it in the Literal or narrow
    this scan.
    """
    labels: set[str] = set()
    for source_dir in SOURCE_DIRS:
        for path in (REPO_ROOT / source_dir).rglob("*.py"):
            if not _is_shipped_source(path.relative_to(REPO_ROOT)):
                continue
            labels.update(ENDPOINT_LABEL_PATTERN.findall(path.read_text(encoding="utf-8")))
    return labels


def test_source_scan_finds_the_known_labels():
    """Guard the scan itself, so an empty result cannot pass the next test."""
    assert {"semantic_search", "tool_catalog", "virtual_server_tools"} <= _labels_in_source()


def test_every_endpoint_label_in_source_is_accepted():
    assert _labels_in_source() - _accepted_endpoints() == set()


@pytest.mark.parametrize("endpoint", ["virtual_server_tools", "tool_catalog", None])
def test_prune_event_is_emitted_for_endpoint(endpoint):
    caller = {"username": "alice", "accessible_tools": {"github": {"search"}}}
    tools = [{"name": "search"}, {"name": "delete_repo"}]

    with patch("registry.audit.sink.emit_audit_event") as emit:
        filter_tools_for_user("github", tools, caller, endpoint=endpoint)

    assert emit.call_count == 1
