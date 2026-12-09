"""Access-control tests for the MCP Skills extension listing (issue #1989).

The rule: a skill appears in GET /api/skills/mcp-manifests for a caller
exactly when that caller could read it through GET /api/skills/{path}/content
(``_user_can_access_skill``), and it passes the serving rules. These tests
run the real ``SkillService.list_mcp_manifests_for_user`` over a matrix of
callers and compare it with the content route's own check.
"""

import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from registry.api.skill_routes import _user_can_access_skill
from registry.schemas.skill_models import SkillInfo, VisibilityEnum
from registry.services.skill_service import SkillService

SHA: str = "a" * 64


def _info(
    name: str,
    visibility: VisibilityEnum,
    owner: str = "alice",
    groups: list[str] | None = None,
) -> SkillInfo:
    return SkillInfo(
        id=str(uuid.uuid4()),
        path=f"/skills/{name}",
        name=name,
        description="d",
        skill_md_url="https://example.com/SKILL.md",
        visibility=visibility,
        allowed_groups=groups or [],
        owner=owner,
    )


def _doc(
    name: str,
) -> dict[str, Any]:
    return {
        "path": f"/skills/{name}",
        "name": name,
        "tags": [],
        "is_enabled": True,
        "resource_manifest": None,
        "content_integrity": {
            "file_hashes": [{"path": "SKILL.md", "sha256": SHA, "size_bytes": 3}],
            "drift_detected": False,
            "skill_md_frontmatter": {"name": name, "description": "d"},
        },
    }


SKILLS: list[SkillInfo] = [
    _info("public-one", VisibilityEnum.PUBLIC),
    _info("private-alice", VisibilityEnum.PRIVATE, owner="alice"),
    _info("group-secret", VisibilityEnum.GROUP, groups=["secret-group"]),
]

CALLERS: dict[str, dict[str, Any]] = {
    "admin": {"username": "root", "is_admin": True, "groups": [], "ui_permissions": {}},
    "owner": {
        "username": "alice",
        "is_admin": False,
        "groups": [],
        "ui_permissions": {"list_skills": ["all"]},
        "accessible_skills": ["all"],
    },
    "group_member": {
        "username": "bob",
        "is_admin": False,
        "groups": ["secret-group"],
        "ui_permissions": {"list_skills": ["all"]},
        "accessible_skills": ["all"],
    },
    "outsider": {
        "username": "carol",
        "is_admin": False,
        "groups": ["other"],
        "ui_permissions": {"list_skills": ["all"]},
        "accessible_skills": ["all"],
    },
    "view_all_outsider": {
        "username": "dave",
        "is_admin": False,
        "groups": ["other"],
        "ui_permissions": {"list_skills": ["all"], "view_all": ["all"]},
        "accessible_skills": ["all"],
    },
    "named_grant_only": {
        "username": "erin",
        "is_admin": False,
        "groups": ["secret-group"],
        "ui_permissions": {"list_skills": ["public-one"]},
        "accessible_skills": ["public-one"],
    },
    "no_list_grant": {
        "username": "frank",
        "is_admin": False,
        "groups": ["secret-group"],
        "ui_permissions": {},
        "accessible_skills": [],
    },
    "anonymous": None,
}


def _service() -> SkillService:
    service = SkillService()

    async def fake_list_skills(include_disabled=False, tag=None):
        return list(SKILLS)

    async def fake_list_by_paths(paths, fields=None):
        return {path: _doc(path.removeprefix("/skills/")) for path in paths}

    service.list_skills = fake_list_skills
    repo = MagicMock()
    repo.list_by_paths = AsyncMock(side_effect=fake_list_by_paths)
    service._repo = repo
    return service


def _content_readable(
    caller: dict[str, Any] | None,
) -> set[str]:
    """What the content route would let this caller read."""
    if caller is None:
        return set()
    readable = set()
    for info in SKILLS:
        card = SimpleNamespace(
            name=info.name,
            visibility=info.visibility,
            owner=info.owner,
            allowed_groups=info.allowed_groups,
        )
        if _user_can_access_skill(card, caller):
            readable.add(info.path)
    return readable


@pytest.mark.unit
@pytest.mark.asyncio
class TestManifestAccessMatrix:
    @pytest.mark.parametrize("caller_name", list(CALLERS))
    async def test_listed_equals_content_readable(self, caller_name):
        caller = CALLERS[caller_name]
        result = await _service().list_mcp_manifests_for_user(caller)
        listed = {skill.path for skill in result.skills}
        assert listed == _content_readable(caller), caller_name

    async def test_view_all_does_not_widen_the_list(self):
        result = await _service().list_mcp_manifests_for_user(CALLERS["view_all_outsider"])
        assert {s.path for s in result.skills} == {"/skills/public-one"}

    async def test_view_all_still_widens_api_skills(self):
        visible = await _service().list_skills_for_user(CALLERS["view_all_outsider"])
        assert len(visible) == len(SKILLS)

    async def test_admin_sees_every_skill(self):
        result = await _service().list_mcp_manifests_for_user(CALLERS["admin"])
        assert len(result.skills) == len(SKILLS)

    async def test_one_bulk_read(self):
        service = _service()
        await service.list_mcp_manifests_for_user(CALLERS["admin"])
        assert service._repo.list_by_paths.await_count == 1

    async def test_failed_bulk_read_raises_instead_of_empty(self):
        service = _service()
        service._repo.list_by_paths = AsyncMock(return_value={})
        with pytest.raises(RuntimeError):
            await service.list_mcp_manifests_for_user(CALLERS["admin"])

    async def test_nothing_readable_skips_the_bulk_read(self):
        service = _service()
        result = await service.list_mcp_manifests_for_user(CALLERS["no_list_grant"])
        assert result.skills == []
        assert service._repo.list_by_paths.await_count == 0


@pytest.mark.unit
@pytest.mark.asyncio
class TestMcpStatus:
    async def test_served(self):
        status = await _service().get_mcp_status("/skills/public-one", include_detail=True)
        assert status.served is True and status.reason is None

    async def test_reason_without_detail(self):
        service = _service()
        doc = _doc("public-one")
        doc["content_integrity"]["skill_md_frontmatter"] = None
        doc["content_integrity"]["skill_md_frontmatter_problem"] = "frontmatter_ambiguous: yes"
        service._repo.list_by_paths = AsyncMock(return_value={"/skills/public-one": doc})
        hidden = await service.get_mcp_status("/skills/public-one", include_detail=False)
        shown = await service.get_mcp_status("/skills/public-one", include_detail=True)
        assert hidden.served is False and not hidden.reason.endswith("yes")
        assert shown.reason.endswith(": yes")
