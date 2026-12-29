"""Fail when registry code compares an owner name with the caller's username.

Ownership is decided in one place, registry/auth/ownership.py, by account id
with a mode-controlled fallback to the owner name. A new comparison of
``registered_by``, ``owner``, ``created_by`` or ``submitted_by`` with a
username elsewhere would skip that rule. Ratings keep their own comparison in
registry/services/rating_service.py until ratings move to account ids.

Whitespace is collapsed before matching, so a comparison split over several
lines is still found.
"""

import re
from pathlib import Path

import pytest

REGISTRY_DIR: Path = Path(__file__).resolve().parents[2] / "registry"
ALLOWED_FILES: frozenset[str] = frozenset(
    {
        "registry/auth/ownership.py",
        "registry/services/rating_service.py",
    }
)
OWNER_NAME: str = r"(?:registered_by|\bowner\b|created_by|submitted_by)"
NAME_OWNERSHIP_PATTERNS: list[str] = [
    OWNER_NAME + r"[\"']?\s*\)?\s*[!=]=\s*.{0,60}?username",
    r"username[\"']?\s*\)?\s*[!=]=\s*.{0,40}?" + OWNER_NAME,
    r"[\"']owner[\"']\s*:\s*username",
    r"get\([\"']user[\"']\)\s*[!=]=\s*username",
]


def _collapsed_source(
    path: Path,
) -> str:
    """Return the file's text with every run of whitespace replaced by one space."""
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def _findings() -> list[str]:
    """Return ``file: snippet`` for every match outside the allowed files."""
    findings = []
    for path in sorted(REGISTRY_DIR.rglob("*.py")):
        relative = path.relative_to(REGISTRY_DIR.parent).as_posix()
        if relative in ALLOWED_FILES:
            continue
        text = _collapsed_source(path)
        for pattern in NAME_OWNERSHIP_PATTERNS:
            for match in re.finditer(pattern, text):
                findings.append(f"{relative}: {match.group(0)}")
    return findings


@pytest.mark.unit
def test_no_owner_name_comparisons_outside_the_ownership_module():
    """Every ownership decision goes through registry.auth.ownership."""
    findings = _findings()
    assert findings == [], (
        "Owner names compared with a username outside registry/auth/ownership.py. "
        "Use is_owner, is_owner_or_admin, owner_fields_match or owner_query_clauses:\n"
        + "\n".join(findings)
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "snippet",
    [
        'if server.get("registered_by") == user_context.get("username"):',
        'if not is_admin and existing.get(\n    "registered_by"\n) != user_context["username"]:',
        "return skill.owner == user_context.get('username')",
        "if username != registered_by:",
        '{"visibility": "private", "owner": username}',
        "job.submitted_by != user_context['username']",
        'if entry.get("user") == username:',
    ],
)
def test_patterns_catch_known_forms(
    snippet: str,
):
    """The patterns find the comparison shapes the registry used to have."""
    text = re.sub(r"\s+", " ", snippet)
    assert any(re.search(pattern, text) for pattern in NAME_OWNERSHIP_PATTERNS)


@pytest.mark.unit
@pytest.mark.parametrize(
    "snippet",
    [
        'registered_by=user_context["username"],',
        '"registered_by": user_context.get("username"),',
        "owner_fields_match(job.submitter_owner_id, job.submitted_by, user_context)",
    ],
)
def test_patterns_ignore_assignments(
    snippet: str,
):
    """Writing the owner name at create time is not a comparison."""
    text = re.sub(r"\s+", " ", snippet)
    assert not any(re.search(pattern, text) for pattern in NAME_OWNERSHIP_PATTERNS)
