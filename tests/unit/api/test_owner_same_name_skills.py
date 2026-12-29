"""Two accounts with the same username must not share skill ownership.

Covers the skill owner checks in the routes, the service list filter and the
shared visibility check, in every OWNERSHIP_ID_MATCH_MODE.
"""

import uuid
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from registry.api.skill_routes import (
    _is_owner_or_admin,
    _user_can_access_skill,
    _user_can_modify_skill,
)
from registry.auth import ownership
from registry.schemas.skill_models import (
    SkillCard,
    SkillInfo,
    VisibilityEnum,
)
from registry.services.skill_service import SkillService
from registry.services.visibility import user_can_access_skill

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
SKILL_PATH: str = "/skills/dana-skill"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]
NAME_MODES: list[str] = ["legacy", "warn"]


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
    is_admin: bool = False,
) -> dict[str, Any]:
    """A caller holding every skill grant, so only ownership decides."""
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": [],
        "accessible_skills": ["all"],
        "ui_permissions": {
            "list_skills": ["all"],
            "modify_skill": ["all"],
            "delete_skill": ["all"],
            "toggle_skill": ["all"],
        },
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


def _skill(
    owner_id: str | None = DANA_ID,
    visibility: VisibilityEnum = VisibilityEnum.PRIVATE,
) -> SkillCard:
    """A skill owned by dana."""
    return SkillCard(
        name="dana-skill",
        description="A skill",
        path=SKILL_PATH,
        skill_md_url="https://example.com/SKILL.md",
        owner="dana",
        owner_id=owner_id,
        visibility=visibility,
    )


def _skill_info(
    owner_id: str | None = DANA_ID,
) -> SkillInfo:
    """The list projection of a private skill owned by dana."""
    return SkillInfo(
        id=str(uuid.uuid4()),
        path=SKILL_PATH,
        name="dana-skill",
        description="A skill",
        skill_md_url="https://example.com/SKILL.md",
        visibility=VisibilityEnum.PRIVATE,
        owner="dana",
        owner_id=owner_id,
        is_enabled=True,
    )


@pytest.mark.unit
class TestSkillRouteChecks:
    """Read and modify checks in skill_routes."""

    @pytest.mark.parametrize(
        "check",
        [_user_can_access_skill, _user_can_modify_skill, _is_owner_or_admin],
    )
    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_id_record(self, check, mode):
        with patch(MODE_SETTING, mode):
            assert check(_skill(), _ctx("dana.smith"))
            assert not check(_skill(), _ctx(account_id=OTHER_DANA_ID))
            assert not check(_skill(), _ctx(account_id=None))

    @pytest.mark.parametrize(
        "check",
        [_user_can_access_skill, _user_can_modify_skill, _is_owner_or_admin],
    )
    def test_legacy_record_per_mode(self, check):
        caller = _ctx(account_id=OTHER_DANA_ID)
        for mode, expected in (("legacy", True), ("warn", True), ("strict", False)):
            with patch(MODE_SETTING, mode):
                assert check(_skill(owner_id=None), caller) is expected

    @pytest.mark.parametrize(
        "check",
        [_user_can_access_skill, _user_can_modify_skill, _is_owner_or_admin],
    )
    def test_admin_allowed(self, check):
        admin = _ctx("root", "kc-sub-root", is_admin=True)
        with patch(MODE_SETTING, "strict"):
            assert check(_skill(owner_id=None), admin)
            assert check(_skill(), admin)


@pytest.mark.unit
@pytest.mark.asyncio
class TestSkillVisibilityHelper:
    """The shared visibility check used by search, ARD and the duplicate check."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_id_record(self, mode):
        with patch(MODE_SETTING, mode):
            assert await user_can_access_skill(
                SKILL_PATH, "private", "dana", [], _ctx("dana.smith"), owner_id=DANA_ID
            )
            assert not await user_can_access_skill(
                SKILL_PATH, "private", "dana", [], _ctx(account_id=OTHER_DANA_ID), owner_id=DANA_ID
            )

    @pytest.mark.parametrize(("mode", "expected"), [("warn", True), ("strict", False)])
    async def test_legacy_record(self, mode, expected):
        caller = _ctx(account_id=OTHER_DANA_ID)
        with patch(MODE_SETTING, mode):
            allowed = await user_can_access_skill(
                SKILL_PATH, "private", "dana", [], caller, owner_id=None
            )
        assert allowed is expected

    async def test_owner_id_is_required(self):
        with pytest.raises(TypeError):
            await user_can_access_skill(SKILL_PATH, "private", "dana", [], _ctx())


@pytest.mark.unit
@pytest.mark.asyncio
class TestSkillServiceListFilter:
    """list_skills_for_user keeps private skills for their owner only."""

    async def _list(self, skills: list[SkillInfo], caller: dict[str, Any], mode: str):
        service = SkillService()
        with (
            patch.object(service, "list_skills", AsyncMock(return_value=skills)),
            patch(MODE_SETTING, mode),
        ):
            return await service.list_skills_for_user(caller)

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_id_record(self, mode):
        skills = [_skill_info()]
        assert await self._list(skills, _ctx("dana.smith"), mode) == skills
        assert await self._list(skills, _ctx(account_id=OTHER_DANA_ID), mode) == []

    @pytest.mark.parametrize(("mode", "count"), [("legacy", 1), ("warn", 1), ("strict", 0)])
    async def test_legacy_record(self, mode, count):
        skills = [_skill_info(owner_id=None)]
        listed = await self._list(skills, _ctx(account_id=OTHER_DANA_ID), mode)
        assert len(listed) == count
