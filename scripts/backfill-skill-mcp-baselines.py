#!/usr/bin/env python3
"""Prepare skills to be served through the MCP Skills extension (issue #1989).

An MCP client checks every file of a skill against a SHA-256 and a size, and
compares the listed frontmatter with what it parses from SKILL.md. The
registry lists a skill only when its integrity baseline covers every file and
holds the frontmatter parsed from the hashed SKILL.md. This script fills in
what older skills lack, then reports every skill that will still be left out
and why.

Per skill:

- Drifted content is never re-baselined; it is reported.
- A skill with no baseline gets one, computed the same way registration does
  (trust on first use). Inline (federated) skills are hashed from the stored
  SKILL.md, with no fetch.
- A baseline without parsed frontmatter gets it, after the script checks that
  the fetched SKILL.md still matches the stored hash.
- With --fill-missing-files, manifest files without a hash are hashed and
  hashes of files no longer in the manifest are removed.

Run it inside the registry container, so it uses the registry's SSRF guard
and skill credentials:

    docker compose exec registry /app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py \\
        --apply --limit 50

On Amazon ECS (needs ECS Exec on the registry service):

    aws ecs execute-command --cluster <cluster> --task <registry-task-id> \\
        --container registry --interactive \\
        --command "/app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py --apply --limit 50"
"""

import argparse
import asyncio
import hashlib
import logging
import sys
import time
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
DEFAULT_PAUSE_SECONDS: float = 0.5
ACTION_NONE: str = "ok"
ACTION_BASELINE: str = "computed baseline"
ACTION_FRONTMATTER: str = "parsed frontmatter"
ACTION_FILES: str = "synced files"
# What a dry run says it would do, keyed by the action it would take.
PLANNED_ACTIONS: dict[str, str] = {
    "computed baseline": "would compute baseline",
    "parsed frontmatter": "would parse frontmatter",
    "synced files": "would sync files",
}
ACTION_SKIPPED_DRIFT: str = "skipped (drifted)"
ACTION_SKIPPED_MISMATCH: str = "skipped (SKILL.md no longer matches its hash)"
ACTION_FAILED: str = "failed"


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fill in skill baselines and frontmatter for the MCP Skills extension",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Inside the registry container (the image has no uv; use its venv python)
    # Dry run (default): report what would change and what stays skipped
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py

    # Apply to at most 50 skills that need a fetch, then rerun for the rest
    docker compose exec registry /app/.venv/bin/python \\
        scripts/backfill-skill-mcp-baselines.py --apply --limit 50

    # One skill, also hashing manifest files the baseline misses
    docker compose exec registry /app/.venv/bin/python \\
        scripts/backfill-skill-mcp-baselines.py --apply --skill pdf-tools --fill-missing-files
""",
    )
    parser.add_argument("--apply", action="store_true", help="Write changes (default: dry run)")
    parser.add_argument(
        "--skill",
        action="append",
        default=[],
        help="Process only this skill name or path (repeatable)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most this many skills that need a fetch. 0 means all",
    )
    parser.add_argument(
        "--fill-missing-files",
        action="store_true",
        help="Hash manifest files without a hash and drop hashes of removed files",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=DEFAULT_PAUSE_SECONDS,
        help=f"Pause between fetched skills (default: {DEFAULT_PAUSE_SECONDS})",
    )
    add_connection_args(parser)
    return parser.parse_args()


def _needs_frontmatter(
    skill: Any,
) -> bool:
    """True when a baseline predates the MCP Skills extension."""
    integrity = skill.content_integrity
    return (
        integrity is not None
        and integrity.skill_md_frontmatter is None
        and not integrity.skill_md_frontmatter_problem
    )


def _stored_skill_md_hash(
    skill: Any,
) -> str | None:
    """The baseline's SHA-256 for SKILL.md, or None."""
    for file_hash in skill.content_integrity.file_hashes:
        if file_hash.path == "SKILL.md":
            return file_hash.sha256
    return None


async def _inline_baseline(
    skill: Any,
) -> Any:
    """Baseline for an inline (federated) skill, from the stored SKILL.md."""
    from registry.schemas.skill_models import ContentIntegrity
    from registry.services.skill_frontmatter import parse_frontmatter_for_mcp
    from registry.services.skill_mcp import problem_text
    from registry.services.skill_service import (
        _composite_hash,
        _file_hash,
    )

    content = skill.skill_md_content.encode("utf-8")
    file_hashes = [_file_hash("SKILL.md", content)]
    parsed = await asyncio.to_thread(parse_frontmatter_for_mcp, content)
    return ContentIntegrity(
        composite_hash=_composite_hash(file_hashes),
        file_hashes=file_hashes,
        skill_md_frontmatter=parsed.frontmatter,
        skill_md_frontmatter_problem=problem_text(parsed.problem, parsed.detail),
    )


async def _fetched_baseline(
    skill: Any,
) -> Any:
    """Baseline for a URL-based skill, computed the way registration does."""
    from registry.services.skill_service import (
        _compute_content_integrity,
        _decrypt_skill_auth,
    )

    auth_scheme, credential, header_name = _decrypt_skill_auth(skill)
    raw_url = str(skill.skill_md_raw_url or skill.skill_md_url)
    return await _compute_content_integrity(
        raw_url, skill.resource_manifest, auth_scheme, credential, header_name
    )


async def _frontmatter_from_fetch(
    skill: Any,
) -> Any:
    """Parse frontmatter from a fresh SKILL.md fetch, or None if it no longer matches."""
    from registry.services.skill_frontmatter import parse_frontmatter_for_mcp
    from registry.services.skill_service import (
        _decrypt_skill_auth,
        _fetch_bytes_for_hash,
    )
    from registry.utils.url_guard import guarded_async_client

    if skill.skill_md_content:
        content = skill.skill_md_content.encode("utf-8")
    else:
        auth_scheme, credential, header_name = _decrypt_skill_auth(skill)
        raw_url = str(skill.skill_md_raw_url or skill.skill_md_url)
        async with guarded_async_client() as client:
            content = await _fetch_bytes_for_hash(
                client, raw_url, "SKILL.md", auth_scheme, credential, header_name
            )
    if content is None or hashlib.sha256(content).hexdigest() != _stored_skill_md_hash(skill):
        return None
    return await asyncio.to_thread(parse_frontmatter_for_mcp, content)


async def _write_integrity(
    service: Any,
    skill: Any,
    integrity: Any,
) -> None:
    """Store a baseline, and the content version when the skill has none."""
    updates: dict[str, Any] = {"content_integrity": integrity.model_dump(mode="json")}
    if not skill.content_version:
        updates["content_version"] = _stored_skill_md_hash_from(integrity)[:16]
    await service.update_skill(skill.path, updates)


def _stored_skill_md_hash_from(
    integrity: Any,
) -> str:
    """The SKILL.md hash inside a freshly built baseline."""
    return next(h.sha256 for h in integrity.file_hashes if h.path == "SKILL.md")


async def _process_skill(
    service: Any,
    skill: Any,
    apply: bool,
    fill_missing_files: bool,
) -> tuple[str, bool]:
    """Bring one skill's baseline up to date.

    Returns:
        (the action taken or planned, whether it needed an outbound fetch)
    """
    from registry.services.skill_mcp import problem_text

    integrity = skill.content_integrity
    if integrity is not None and integrity.drift_detected:
        return ACTION_SKIPPED_DRIFT, False
    if integrity is None:
        fetch = not skill.skill_md_content
        if not apply:
            return PLANNED_ACTIONS[ACTION_BASELINE], fetch
        built = await (_fetched_baseline(skill) if fetch else _inline_baseline(skill))
        if built is None:
            return ACTION_FAILED, fetch
        await _write_integrity(service, skill, built)
        return ACTION_BASELINE, fetch
    if _needs_frontmatter(skill):
        if not apply:
            return PLANNED_ACTIONS[ACTION_FRONTMATTER], not skill.skill_md_content
        parsed = await _frontmatter_from_fetch(skill)
        if parsed is None:
            return ACTION_SKIPPED_MISMATCH, True
        updated = integrity.model_copy(
            update={
                "skill_md_frontmatter": parsed.frontmatter,
                "skill_md_frontmatter_problem": problem_text(parsed.problem, parsed.detail),
            }
        )
        await service.update_skill(
            skill.path, {"content_integrity": updated.model_dump(mode="json")}
        )
        return ACTION_FRONTMATTER, not skill.skill_md_content
    if fill_missing_files:
        if not apply:
            return PLANNED_ACTIONS[ACTION_FILES], True
        hashed, failed = await service.sync_baseline_with_manifest(skill)
        if hashed or failed:
            return f"{ACTION_FILES} ({len(hashed)} hashed, {len(failed)} unreachable)", True
    return ACTION_NONE, False


async def _select_skills(
    service: Any,
    names: list[str],
) -> list[Any]:
    """Load the skills to process, one document at a time."""
    from registry.utils.path_utils import normalize_skill_path

    if names:
        paths = [normalize_skill_path(name) for name in names]
    else:
        infos = await service.list_skills(include_disabled=True)
        paths = [info.path for info in infos]
    skills = []
    for path in sorted(paths):
        skill = await service.get_skill(path)
        if skill is None:
            logger.warning(f"Skill not found: {path}")
            continue
        skills.append(skill)
    return skills


async def _report_reasons(
    service: Any,
    paths: list[str],
) -> int:
    """Log each skill that will still be left out, with its reason. Returns the count."""
    from registry.repositories.factory import get_skill_repository
    from registry.services.skill_mcp import (
        mcp_skip_reason_key,
        mcp_skip_reason_text,
    )
    from registry.services.skill_service import MCP_MANIFEST_FIELDS

    docs = await get_skill_repository().list_by_paths(paths, fields=MCP_MANIFEST_FIELDS)
    skipped = 0
    for path in paths:
        doc = docs.get(path)
        key = mcp_skip_reason_key(doc)
        if key is None:
            continue
        skipped += 1
        logger.info(f"  NOT SERVED {path}: {mcp_skip_reason_text(doc, key, include_detail=True)}")
    return skipped


async def _run(
    args: argparse.Namespace,
) -> dict[str, int]:
    """Process the selected skills and report what stays skipped."""
    from registry.services.skill_service import get_skill_service

    service = get_skill_service()
    skills = await _select_skills(service, args.skill)
    fetched = 0
    remaining = 0
    for skill in skills:
        if args.limit and fetched >= args.limit:
            remaining += 1
            continue
        try:
            action, needed_fetch = await _process_skill(
                service, skill, args.apply, args.fill_missing_files
            )
        except Exception as e:
            logger.exception(f"  {skill.path}: {ACTION_FAILED} ({type(e).__name__})")
            continue
        if action != ACTION_NONE:
            logger.info(f"  {skill.path}: {action}")
        if needed_fetch:
            fetched += 1
            if args.apply and args.pause_seconds > 0:
                await asyncio.sleep(args.pause_seconds)
    skipped = await _report_reasons(service, [skill.path for skill in skills])
    return {"total": len(skills), "fetched": fetched, "remaining": remaining, "skipped": skipped}


async def main() -> None:
    """Parse arguments, run the backfill and print a summary."""
    args = _parse_args()
    start = time.time()
    logger.info("=" * 60)
    logger.info("Skill MCP baseline backfill")
    logger.info(f"Mode: {'APPLY CHANGES' if args.apply else 'DRY RUN'}")
    logger.info("=" * 60)

    apply_connection_overrides(args)
    summary = await _run(args)

    logger.info("=" * 60)
    logger.info(
        f"Skills: {summary['total']}, needed a fetch: {summary['fetched']}, "
        f"still not served: {summary['skipped']}"
    )
    if summary["remaining"]:
        logger.info(f"{summary['remaining']} skills left by --limit; run the script again")
    if not args.apply:
        logger.info("Dry run. Use --apply to make changes.")
    logger.info(f"Completed in {time.time() - start:.1f} seconds")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
