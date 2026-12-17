"""
Listing rules for serving registry skills through the MCP Skills extension (SEP-2640).

The AI Registry tools server (mcpgw) lists a caller's skills with
``GET /api/skills/mcp-manifests``. A skill is listed only when an MCP client
can verify it: every file has a SHA-256 and a size in the integrity baseline,
and the frontmatter parsed from the hashed SKILL.md is what the client will
parse. Every other readable skill is skipped with a reason an owner can act on.

All functions here are pure: they read one raw skill document (the dict
``SkillRepositoryBase.list_by_paths`` returns) and touch no database.

Spec: https://modelcontextprotocol.io/seps/2640-skills-extension
"""

import json
import logging
import re
from typing import Any

from ..schemas.skill_models import (
    SkillMcpManifest,
    SkillMcpManifestFile,
)
from .skill_frontmatter import (
    MCP_PROBLEM_AMBIGUOUS,
    MCP_PROBLEM_NO_FRONTMATTER,
    MCP_PROBLEM_TOO_LARGE,
    MCP_PROBLEM_UNPARSABLE,
    parse_frontmatter_for_mcp,
)

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Constants
SKILL_MD_PATH: str = "SKILL.md"
SECURITY_PENDING_TAG: str = "security-pending"
# fastmcp-slim 4.2.0 limits (fastmcp/skills/_constants.py).
MCP_MAX_SKILL_FILES: int = 512
MCP_MAX_SKILL_BYTES: int = 16 * 1024 * 1024
MCP_MAX_DESCRIPTION_CHARS: int = 1024
MCP_MAX_COMPATIBILITY_CHARS: int = 500
MCP_MAX_LISTED_PATHS_IN_REASON: int = 5
# Agent Skills name rule, as fastmcp enforces it.
MCP_SKILL_NAME_PATTERN = re.compile(r"^(?!-)(?!.*--)[a-z0-9-]{1,64}(?<!-)$")
# Fields the frontmatter fields stored inside content_integrity use.
MCP_FRONTMATTER_FIELDS: tuple[str, ...] = (
    "skill_md_frontmatter",
    "skill_md_frontmatter_problem",
)

# Reason keys, in the order the listing checks them.
REASON_DRIFTED: str = "drifted"
REASON_SCAN_PENDING: str = "scan_pending"
REASON_SCAN_FAILED: str = "scan_failed"
REASON_SECURITY_PENDING: str = "security_pending"
REASON_DISABLED: str = "disabled"
REASON_NO_BASELINE: str = "no_baseline"
REASON_FRONTMATTER_NOT_PARSED: str = "frontmatter_not_parsed"
REASON_NAME_MISMATCH: str = "name_mismatch"
REASON_FRONTMATTER_INVALID: str = "frontmatter_invalid"
REASON_INLINE_WITH_RESOURCES: str = "inline_with_resources"
REASON_INCOMPLETE_BASELINE: str = "incomplete_baseline"
REASON_EXTRA_HASHES: str = "extra_hashes"
REASON_TOO_MANY_FILES: str = "too_many_files"

MCP_REASON_TEXTS: dict[str, str] = {
    REASON_DISABLED: "The skill is disabled",
    REASON_SECURITY_PENDING: (
        "The skill failed its security scan (tag 'security-pending'); rescan it or clear the tag"
    ),
    REASON_NO_BASELINE: "The skill has no integrity baseline; run the baseline backfill",
    REASON_DRIFTED: (
        "The skill's content changed since its baseline; update it with "
        "accept_new_content to accept the new content"
    ),
    REASON_SCAN_PENDING: "The skill's content is waiting for its security scan",
    REASON_SCAN_FAILED: (
        "The skill's content did not pass its security scan; fix it at the source and "
        "update it with accept_new_content"
    ),
    REASON_FRONTMATTER_NOT_PARSED: (
        "The baseline predates the MCP Skills extension; run the baseline backfill"
    ),
    MCP_PROBLEM_NO_FRONTMATTER: "SKILL.md has no leading '---' frontmatter block",
    MCP_PROBLEM_UNPARSABLE: (
        "The frontmatter is invalid YAML, uses an alias or tag, or holds a value JSON cannot carry"
    ),
    MCP_PROBLEM_AMBIGUOUS: (
        "The frontmatter has an unquoted value YAML parsers read differently; quote it"
    ),
    MCP_PROBLEM_TOO_LARGE: "The frontmatter is over 8 KB",
    REASON_NAME_MISMATCH: "The frontmatter name differs from the registry name",
    REASON_FRONTMATTER_INVALID: "A frontmatter field breaks the Agent Skills format",
    REASON_INLINE_WITH_RESOURCES: (
        "The skill's SKILL.md is stored inline but it lists companion files, which cannot be served"
    ),
    REASON_INCOMPLETE_BASELINE: (
        "Some files have no hash; run the baseline backfill with --fill-missing-files"
    ),
    REASON_EXTRA_HASHES: (
        "The baseline has hashes for files no longer in the manifest; refresh resources"
    ),
    REASON_TOO_MANY_FILES: "The skill has more than 512 files or more than 16 MiB in total",
}


def _integrity(
    doc: dict[str, Any],
) -> dict[str, Any] | None:
    """The document's content_integrity subdocument, or None."""
    integrity = doc.get("content_integrity")
    return integrity if isinstance(integrity, dict) else None


def _manifest_paths_from_doc(
    doc: dict[str, Any],
) -> list[str]:
    """Every companion file path in the raw manifest, across all four buckets."""
    manifest = doc.get("resource_manifest")
    if not isinstance(manifest, dict):
        return []
    paths: list[str] = []
    for bucket in ("references", "scripts", "agents", "assets"):
        for entry in manifest.get(bucket) or []:
            if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                paths.append(entry["path"])
    return paths


def _hashes_by_path(
    doc: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Baseline entries keyed by path. Malformed entries are dropped."""
    integrity = _integrity(doc) or {}
    hashes: dict[str, dict[str, Any]] = {}
    for entry in integrity.get("file_hashes") or []:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        sha = entry.get("sha256")
        size = entry.get("size_bytes")
        if isinstance(path, str) and isinstance(sha, str) and isinstance(size, int):
            hashes[path] = entry
    return hashes


def _frontmatter_field_problem(
    frontmatter: dict[str, Any],
) -> bool:
    """True when an optional Agent Skills field has the wrong type or length."""
    if "license" in frontmatter and not isinstance(frontmatter["license"], str):
        return True
    compatibility = frontmatter.get("compatibility")
    if "compatibility" in frontmatter and not (
        isinstance(compatibility, str) and 1 <= len(compatibility) <= MCP_MAX_COMPATIBILITY_CHARS
    ):
        return True
    allowed = frontmatter.get("allowed-tools")
    if "allowed-tools" in frontmatter and not (
        isinstance(allowed, str)
        or (isinstance(allowed, list) and all(isinstance(t, str) for t in allowed))
    ):
        return True
    if "metadata" in frontmatter and not isinstance(frontmatter["metadata"], dict):
        return True
    return False


def _frontmatter_reason(
    doc: dict[str, Any],
) -> str | None:
    """Reason key when the stored frontmatter cannot be served, else None."""
    integrity = _integrity(doc) or {}
    frontmatter = integrity.get("skill_md_frontmatter")
    if not isinstance(frontmatter, dict):
        problem = integrity.get("skill_md_frontmatter_problem")
        if isinstance(problem, str) and problem:
            return problem.split(":", 1)[0].strip()
        return REASON_FRONTMATTER_NOT_PARSED
    if frontmatter.get("name") != doc.get("name"):
        return REASON_NAME_MISMATCH
    name = frontmatter.get("name")
    description = frontmatter.get("description")
    if not isinstance(name, str) or not MCP_SKILL_NAME_PATTERN.match(name):
        return REASON_FRONTMATTER_INVALID
    if not isinstance(description, str) or not description.strip():
        return REASON_FRONTMATTER_INVALID
    if len(description) > MCP_MAX_DESCRIPTION_CHARS or _frontmatter_field_problem(frontmatter):
        return REASON_FRONTMATTER_INVALID
    return None


def frontmatter_serve_problem(
    skill_md: bytes,
    registry_name: str,
) -> str | None:
    """Say why the Skills extension would skip this SKILL.md, else None.

    Applies the listing rule for the frontmatter (``_frontmatter_reason``) to
    the bytes about to be stored, so registration can refuse what listing
    would otherwise skip without telling the registrant.

    Args:
        skill_md: The exact SKILL.md bytes.
        registry_name: The name the skill is registered under.

    Returns:
        A one-line reason, or None when the frontmatter can be served.
    """
    parsed = parse_frontmatter_for_mcp(skill_md)
    doc = {
        "name": registry_name,
        "content_integrity": {
            "skill_md_frontmatter": parsed.frontmatter,
            "skill_md_frontmatter_problem": problem_text(parsed.problem, parsed.detail),
        },
    }
    reason = _frontmatter_reason(doc)
    if reason is None:
        return None
    text = MCP_REASON_TEXTS.get(reason, reason)
    if parsed.detail and reason == MCP_PROBLEM_AMBIGUOUS:
        text = f"{text} (value: {parsed.detail})"
    return text


def _files_reason(
    doc: dict[str, Any],
) -> str | None:
    """Reason key when the files cannot be listed with digests, else None."""
    manifest_paths = _manifest_paths_from_doc(doc)
    if doc.get("skill_md_content") and manifest_paths:
        return REASON_INLINE_WITH_RESOURCES
    missing, extra = baseline_gaps(doc)
    if missing:
        return REASON_INCOMPLETE_BASELINE
    if extra:
        return REASON_EXTRA_HASHES
    hashes = _hashes_by_path(doc)
    total_bytes = sum(entry["size_bytes"] for entry in hashes.values())
    if len(hashes) > MCP_MAX_SKILL_FILES or total_bytes > MCP_MAX_SKILL_BYTES:
        return REASON_TOO_MANY_FILES
    return None


def _shorten_paths(
    paths: list[str],
) -> str:
    """Render a list of paths for a reason, capped so the text stays short."""
    shown = paths[:MCP_MAX_LISTED_PATHS_IN_REASON]
    more = len(paths) - len(shown)
    text = ", ".join(shown)
    return f"{text} and {more} more" if more > 0 else text


def problem_text(
    problem: str | None,
    detail: str | None,
) -> str | None:
    """Combine a frontmatter problem key and its detail for storage.

    Example:
        >>> problem_text("frontmatter_ambiguous", "yes")
        'frontmatter_ambiguous: yes'
    """
    if not problem:
        return None
    return f"{problem}: {detail}" if detail else problem


def baseline_gaps(
    doc: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Compare the baseline with the manifest.

    Returns:
        (files the skill has but the baseline does not hash,
         hashes in the baseline for files the skill no longer has)
    """
    expected = {SKILL_MD_PATH, *_manifest_paths_from_doc(doc)}
    hashed = set(_hashes_by_path(doc))
    return sorted(expected - hashed), sorted(hashed - expected)


def mcp_skip_reason_key(
    doc: dict[str, Any] | None,
) -> str | None:
    """Return why a readable skill is not served over MCP, or None when it is.

    The caller has already decided the user may read the skill. This only
    applies the serving rules, in a fixed order, and returns the first key.

    Drift and a failed security scan are checked before the enabled flag,
    because the registry disables a skill for either one. Reporting
    "disabled" would hide the cause and what the owner should do about it.

    Args:
        doc: Raw skill document, or None when it vanished between reads.

    Returns:
        A key of ``MCP_REASON_TEXTS``, or None when the skill is served.
    """
    if doc is None:
        return REASON_DISABLED
    integrity = _integrity(doc)
    if integrity is not None and integrity.get("drift_detected"):
        return REASON_DRIFTED
    if integrity is not None and integrity.get("scan_status") == "pending":
        return REASON_SCAN_PENDING
    if integrity is not None and integrity.get("scan_status") == "failed":
        return REASON_SCAN_FAILED
    if SECURITY_PENDING_TAG in (doc.get("tags") or []):
        return REASON_SECURITY_PENDING
    if doc.get("is_enabled") is False:
        return REASON_DISABLED
    if integrity is None:
        return REASON_NO_BASELINE
    return _frontmatter_reason(doc) or _files_reason(doc)


def mcp_skip_reason_text(
    doc: dict[str, Any] | None,
    key: str,
    include_detail: bool,
) -> str:
    """Render a reason key as text an owner can act on.

    Args:
        doc: The raw skill document the key came from.
        key: A key returned by ``mcp_skip_reason_key``.
        include_detail: Add file paths, the ambiguous value or the names. Pass
            False for callers who may not read the skill's content, because
            the detail can quote SKILL.md frontmatter.

    Returns:
        The reason text.
    """
    text = MCP_REASON_TEXTS.get(key, key)
    if not include_detail or doc is None:
        return text
    if key in (REASON_INCOMPLETE_BASELINE, REASON_EXTRA_HASHES):
        missing, extra = baseline_gaps(doc)
        paths = missing if key == REASON_INCOMPLETE_BASELINE else extra
        return f"{text}: {_shorten_paths(paths)}"
    if key == MCP_PROBLEM_AMBIGUOUS:
        stored = (_integrity(doc) or {}).get("skill_md_frontmatter_problem") or ""
        detail = stored.split(":", 1)[1].strip() if ":" in stored else ""
        return f"{text}: {detail}" if detail else text
    if key == REASON_NAME_MISMATCH:
        frontmatter = (_integrity(doc) or {}).get("skill_md_frontmatter") or {}
        found = json.dumps(frontmatter.get("name"))
        return f"{text}: frontmatter has {found}, registry has {json.dumps(doc.get('name'))}"
    return text


def mcp_manifest_from_doc(
    doc: dict[str, Any],
) -> SkillMcpManifest:
    """Build the listing entry for a skill ``mcp_skip_reason_key`` passed.

    Files come out SKILL.md first, then in manifest order, so the listing is
    stable between calls.
    """
    hashes = _hashes_by_path(doc)
    # dict.fromkeys keeps the first position of each path and drops repeats.
    ordered_paths = list(dict.fromkeys([SKILL_MD_PATH, *_manifest_paths_from_doc(doc)]))
    files = [
        SkillMcpManifestFile(
            path=path,
            sha256=hashes[path]["sha256"],
            size_bytes=hashes[path]["size_bytes"],
        )
        for path in ordered_paths
    ]
    return SkillMcpManifest(
        name=doc["name"],
        path=doc["path"],
        frontmatter=dict((_integrity(doc) or {})["skill_md_frontmatter"]),
        files=files,
    )


def strip_mcp_frontmatter(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Remove the MCP frontmatter fields from a serialized skill, in place.

    Skill read endpoints let view_all holders through, while the content
    endpoint does not. The stored frontmatter is SKILL.md content, so it never
    leaves through a read endpoint; only the MCP manifests and status
    endpoints use it.

    Args:
        payload: A serialized SkillCard (or any dict with content_integrity).

    Returns:
        The same dict, for chaining.
    """
    integrity = payload.get("content_integrity")
    if isinstance(integrity, dict):
        for field in MCP_FRONTMATTER_FIELDS:
            integrity.pop(field, None)
    return payload
