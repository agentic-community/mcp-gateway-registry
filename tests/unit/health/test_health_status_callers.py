"""Source guard: every caller of get_all_health_status is known, and user-facing ones filter.

get_all_health_status returns every registered server. A route that serves a
user must filter it with server_list_access, or it lists servers the caller
cannot see in GET /api/servers. A new caller fails this test until it is
reviewed and added here.
"""

import ast
from pathlib import Path

import pytest

REGISTRY_DIR: Path = Path(__file__).resolve().parents[3] / "registry"

# Every function allowed to call get_all_health_status, by name.
KNOWN_CALLERS: frozenset[str] = frozenset(
    {
        "healthcheck_api",
        "internal_healthcheck",
        "health_status_http",
    }
)

# The callers that serve a user and so must filter the result.
USER_FACING_CALLERS: frozenset[str] = frozenset({"healthcheck_api", "health_status_http"})


def _calls_named(
    node: ast.AST,
    name: str,
) -> bool:
    """Return True if node contains a call to an attribute or function called name."""
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Attribute) and func.attr == name:
            return True
        if isinstance(func, ast.Name) and func.id == name:
            return True
    return False


def _caller_functions() -> dict[str, ast.AST]:
    """Map each function that calls get_all_health_status to its AST node."""
    callers: dict[str, ast.AST] = {}
    for path in REGISTRY_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if node.name == "get_all_health_status":
                continue
            if _calls_named(node, "get_all_health_status"):
                callers[node.name] = node
    return callers


@pytest.mark.unit
def test_get_all_health_status_callers_are_known() -> None:
    assert set(_caller_functions()) == KNOWN_CALLERS


@pytest.mark.unit
def test_user_facing_callers_filter() -> None:
    callers = _caller_functions()
    for name in USER_FACING_CALLERS:
        assert _calls_named(callers[name], "server_list_access"), (
            f"{name} returns health status to a user without filtering it"
        )
