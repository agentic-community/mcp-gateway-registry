"""Shared setup for the mcpgw tests that need the real fastmcp.

servers/mcpgw is its own uv project, so these tests run in its environment:

    cd servers/mcpgw && uv sync --locked --python 3.14
    uv run --no-sync --with pytest python -m pytest tests -q

The repo-root suite (tests/unit/servers/mcpgw) stubs fastmcp instead and
does not collect this directory.
"""

import sys
from pathlib import Path

# Make server.py, skills_provider.py and http_pool.py importable as top-level
# modules, as they are in the image.
_MCPGW_DIR = Path(__file__).resolve().parents[1]
if str(_MCPGW_DIR) not in sys.path:
    sys.path.insert(0, str(_MCPGW_DIR))
