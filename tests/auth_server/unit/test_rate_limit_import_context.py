"""Regression tests for the /validate rate-limit import (issue #295).

Background: the deployed auth-server used to run ``server.py`` with ``/app`` as
the module root, so sibling modules had to be imported top-level (``import
rate_limiting_config``) and every such import carried a dual-context
try/except. The image now preserves the package layout (``uvicorn
auth_server.server:app`` with ``/app`` holding ``auth_server/`` and
``common/``), so the container and the test suite resolve imports identically
and the dual-context shim is gone.

What still matters, and what these tests pin:

1. The lazy import inside ``_enforce_rate_limit`` must name a module that
   actually resolves -- a wrong path there is invisible until a ``/validate``
   call hits it in production, and login depends on ``/validate``.
2. ``server.py`` must NOT import ``rate_limiting_config`` at module scope. The
   rate-limiting stack pulls in the DocumentDB backend, and /validate has to
   stay importable and cheap when the feature is disabled.
"""

import ast
import importlib
import inspect
from pathlib import Path

import pytest

AUTH_SERVER_DIR = Path(__file__).parent.parent.parent.parent / "auth_server"

_RATE_LIMIT_MODULE = "auth_server.rate_limiting_config"


@pytest.mark.unit
class TestRateLimitImportContext:
    """The enforcement hook's lazy import must resolve, and stay lazy."""

    def test_rate_limiting_config_is_importable(self):
        """The module the hook imports exposes the names /validate needs."""
        module = importlib.import_module(_RATE_LIMIT_MODULE)

        assert hasattr(module, "RATE_LIMITING_ENABLED")
        assert callable(module.get_rate_limiter)

    def test_enforce_rate_limit_imports_a_resolvable_module(self):
        """Every module imported inside _enforce_rate_limit must import cleanly.

        Parses the function's source and imports what it names, so a typo or a
        stale path fails here instead of on a production /validate call.
        """
        from auth_server.server import _enforce_rate_limit

        tree = ast.parse(inspect.getsource(_enforce_rate_limit).strip())
        imported = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        ]

        assert _RATE_LIMIT_MODULE in imported, (
            f"_enforce_rate_limit must import {_RATE_LIMIT_MODULE}; found: {imported}"
        )
        for module_name in imported:
            importlib.import_module(module_name)

    def test_rate_limiting_config_not_imported_at_module_scope(self):
        """server.py must keep the rate-limiting stack out of its import graph."""
        tree = ast.parse((AUTH_SERVER_DIR / "server.py").read_text())

        top_level = [
            node.module for node in tree.body if isinstance(node, ast.ImportFrom) and node.module
        ]

        assert _RATE_LIMIT_MODULE not in top_level, (
            f"{_RATE_LIMIT_MODULE} must not be imported at module scope; it drags "
            "the DocumentDB rate-limit backend into every /validate import. Use "
            "the lazy import inside _enforce_rate_limit."
        )
