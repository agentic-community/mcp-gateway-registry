"""The IAM UI's MCP method checkboxes must match the server's STANDARD_METHODS.

frontend/src/components/IAMGroups.tsx keeps its own copy of the list. If the
two drift, the UI offers methods new scopes do not get, or hides ones they do.
"""

import re
from pathlib import Path

import pytest

from registry.services.scope_service import STANDARD_METHODS

_IAM_GROUPS = (
    Path(__file__).resolve().parents[2] / "frontend" / "src" / "components" / "IAMGroups.tsx"
)


def _ui_methods() -> list[str]:
    source = _IAM_GROUPS.read_text()
    match = re.search(r"const MCP_METHODS = \[(.*?)\];", source, re.DOTALL)
    assert match, "MCP_METHODS not found in IAMGroups.tsx"
    return re.findall(r"'([^']+)'", match.group(1))


@pytest.mark.unit
def test_ui_methods_match_standard_methods():
    assert _ui_methods() == STANDARD_METHODS


@pytest.mark.unit
def test_skills_methods_are_standard():
    assert "skills/list" in STANDARD_METHODS
    assert "skills/get" in STANDARD_METHODS
