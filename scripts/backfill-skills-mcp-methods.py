#!/usr/bin/env python3
"""Grant the MCP Skills extension methods wherever resources/read is granted.

The AI Registry tools server can serve the MCP Skills extension (SEP-2640,
issue #1989): the JSON-RPC methods ``skills/list`` and ``skills/get``. The
auth server checks every MCP method against the caller's scopes, and scopes
created before this release do not list the two new methods, so a non-admin
caller would get 403 on ``skills/list``.

This one-time migration adds ``skills/list`` and ``skills/get`` to every
``server_access`` entry whose ``methods`` already contains ``resources/read``.
A caller who may read a server's resources may list the skills those
resources make up; the registry still filters the list per caller. Entries
that grant ``all`` or ``*`` already cover the new methods and are left alone.
New scopes get the methods from ``STANDARD_METHODS``.

Run it BEFORE setting ``MCPGW_SKILLS_EXTENSION_ENABLED=true``.

The migration is IDEMPOTENT and writes with a compare-and-set, so it never
overwrites a group someone edited while it ran. Re-run it to pick those up.

Usage (inside the registry container, where the registry environment is set):
    # Dry run (default): report what would change
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skills-mcp-methods.py

    # Apply, then reload auth-server scopes
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skills-mcp-methods.py --apply

From a host shell, ``uv run python scripts/backfill-skills-mcp-methods.py`` works
when the database host in the environment resolves there.

The connection comes from the registry environment (STORAGE_BACKEND,
DOCUMENTDB_HOST, a local .env) or from ``--host`` and friends, exactly as in
scripts/backfill-skill-list-scope.py. The password and SECRET_KEY are read
from the environment only.
"""

import argparse
import asyncio
import copy
import logging
import sys
from pathlib import Path
from typing import Any

# Make the repo root and this directory importable however the script is run.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _path in (_REPO_ROOT, _SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _mongo_conn_args import (  # noqa: E402
    add_connection_args,
    apply_connection_overrides,
)

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Constants
TRIGGER_METHOD: str = "resources/read"
SKILLS_METHODS: tuple[str, ...] = ("skills/list", "skills/get")
WILDCARD_METHODS: frozenset[str] = frozenset({"all", "*"})


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Add skills/list and skills/get wherever resources/read is granted",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Dry run (default), connection from environment / .env
    uv run python scripts/backfill-skills-mcp-methods.py

    # Apply
    uv run python scripts/backfill-skills-mcp-methods.py --apply

    # Inside the registry container (Docker Compose)
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skills-mcp-methods.py --apply
""",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the changes (default is a dry run)",
    )
    add_connection_args(parser)
    return parser.parse_args()


def _entry_needs_skills_methods(
    entry: Any,
) -> bool:
    """True when a server_access entry grants resources/read but not both skills methods."""
    if not isinstance(entry, dict):
        return False
    methods = entry.get("methods")
    if not isinstance(methods, list) or TRIGGER_METHOD not in methods:
        return False
    if WILDCARD_METHODS & set(methods):
        return False
    return any(method not in methods for method in SKILLS_METHODS)


def _with_skills_methods(
    server_access: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return a copy of server_access with the skills methods added where they belong.

    Args:
        server_access: A group's stored server_access list (not modified).

    Returns:
        (the new list, the server names of the entries that changed)
    """
    updated = copy.deepcopy(server_access)
    changed: list[str] = []
    for entry in updated:
        if not _entry_needs_skills_methods(entry):
            continue
        for method in SKILLS_METHODS:
            if method not in entry["methods"]:
                entry["methods"].append(method)
        changed.append(str(entry.get("server", "?")))
    return updated, changed


async def _run_backfill(
    dry_run: bool,
) -> dict[str, int]:
    """Add the skills methods to every group that needs them.

    Returns:
        Counts of groups changed, entries changed, and groups skipped because
        they changed during the run.
    """
    from registry.repositories.factory import get_scope_repository
    from registry.services.scope_service import trigger_auth_server_reload

    scope_repo = get_scope_repository()
    all_access = await scope_repo.list_server_access()
    summary = {"groups_changed": 0, "entries_changed": 0, "groups_conflicted": 0}

    for group_name, server_access in sorted(all_access.items()):
        updated, changed = _with_skills_methods(server_access)
        if not changed:
            continue
        logger.info(f"  {group_name}: add {list(SKILLS_METHODS)} to {changed}")
        summary["entries_changed"] += len(changed)
        if dry_run:
            summary["groups_changed"] += 1
            continue
        if await scope_repo.replace_server_access(group_name, server_access, updated):
            summary["groups_changed"] += 1
        else:
            summary["groups_conflicted"] += 1

    if not dry_run and summary["groups_changed"]:
        reloaded = await trigger_auth_server_reload()
        logger.info(f"Triggered auth-server scope reload: success={reloaded}")
    return summary


async def main() -> None:
    """Parse arguments, run the backfill and print a summary."""
    args = _parse_args()
    dry_run = not args.apply

    logger.info("=" * 60)
    logger.info("Skills MCP methods backfill")
    logger.info(f"Mode: {'DRY RUN' if dry_run else 'APPLY CHANGES'}")
    logger.info("=" * 60)

    # Apply CLI connection overrides before the registry config is imported.
    apply_connection_overrides(args)
    summary = await _run_backfill(dry_run)

    verb = "Would change" if dry_run else "Changed"
    logger.info("=" * 60)
    logger.info(f"{verb} {summary['groups_changed']} groups, {summary['entries_changed']} entries")
    if summary["groups_conflicted"]:
        logger.warning(
            f"{summary['groups_conflicted']} groups changed during the run and were left "
            "alone; run the script again"
        )
    if dry_run:
        logger.info("Dry run. Use --apply to make changes.")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
