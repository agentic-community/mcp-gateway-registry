"""Enforce the package dependency direction between the deployables.

The registry and the auth-server are separate containers. They share code
through the top-level ``common`` package, and that sharing is only sound if the
dependency arrows point one way:

    auth_server -> common <- registry

Before this was enforced, ``auth_server/server.py`` imported 30 registry
modules (transitively 106 of them, ~44k lines), which is why
``docker/Dockerfile.auth`` had to ``COPY registry/`` into the auth image, and
``registry/api/wellknown_routes.py`` imported ``common.providers`` in the
other direction. Either edge means a change to one deployable can break the
other at import time and both images have to ship both trees.

These tests parse the source with ``ast`` rather than importing anything, so a
violation is reported as a file and line number instead of an import error, and
function-local (deferred) imports are caught as well as module-level ones.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.core]

_REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# package under test -> package names it must never import
_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "common": ("registry", "auth_server"),
    "auth_server": ("registry",),
    "registry": ("auth_server",),
}


def _python_files(package: str) -> list[Path]:
    return sorted(p for p in (_REPO_ROOT / package).rglob("*.py") if "__pycache__" not in p.parts)


def _imported_roots(path: Path) -> set[tuple[str, int]]:
    """Return every (root package, line) this file imports, absolute imports only.

    Relative imports cannot cross a top-level package boundary, so they are
    irrelevant here.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add((alias.name.split(".")[0], node.lineno))
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            found.add((node.module.split(".")[0], node.lineno))
    return found


@pytest.mark.parametrize(("package", "forbidden"), sorted(_FORBIDDEN.items()))
def test_package_does_not_import_forbidden_packages(
    package: str,
    forbidden: tuple[str, ...],
) -> None:
    """No file in ``package`` may import any of ``forbidden``."""
    violations: list[str] = []
    for path in _python_files(package):
        for root, lineno in _imported_roots(path):
            if root in forbidden:
                rel = path.relative_to(_REPO_ROOT)
                violations.append(f"{rel}:{lineno} imports {root}")

    assert not violations, (
        f"{package}/ must not import {' or '.join(forbidden)}. Move the shared "
        f"code into common/ instead (see common/__init__.py). Violations:\n  "
        + "\n  ".join(sorted(violations))
    )


def test_common_package_is_non_empty() -> None:
    """Guard against the tests above passing because common/ was emptied out."""
    files = _python_files("common")
    assert len(files) > 20, f"expected the shared package to have real content, found {files}"
