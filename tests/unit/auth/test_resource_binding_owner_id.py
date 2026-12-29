"""Token binding to a private agent or skill follows the account id rule."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.auth import (
    ownership,
    resource_binding,
)
from registry.schemas.skill_models import (
    SkillCard,
    VisibilityEnum,
)
from tests.fixtures.factories import AgentCardFactory

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
) -> dict[str, Any]:
    """A non-admin caller with agent access."""
    return {
        "username": username,
        "is_admin": False,
        "groups": [],
        "accessible_agents": ["dana-agent"],
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


async def _bind_agent(
    owner_id: str | None,
    caller: dict[str, Any],
    mode: str,
) -> bool:
    """Ask whether the caller may bind a token to dana's private agent."""
    card = AgentCardFactory(
        path="/dana-agent",
        registered_by="dana",
        owner_id=owner_id,
        visibility="private",
    )
    service = MagicMock()
    service.get_agent_info = AsyncMock(return_value=card)
    with (
        patch("registry.services.agent_service.agent_service", service),
        patch(MODE_SETTING, mode),
    ):
        return await resource_binding.validate_user_can_bind_resource("agent", "dana-agent", caller)


async def _bind_skill(
    owner_id: str | None,
    caller: dict[str, Any],
    mode: str,
) -> bool:
    """Ask whether the caller may bind a token to dana's private skill."""
    skill = SkillCard(
        name="dana-skill",
        description="A skill",
        path="/skills/dana-skill",
        skill_md_url="https://example.com/SKILL.md",
        owner="dana",
        owner_id=owner_id,
        visibility=VisibilityEnum.PRIVATE,
    )
    service = MagicMock()
    service.get_skill = AsyncMock(return_value=skill)
    with (
        patch("registry.services.skill_service.get_skill_service", return_value=service),
        patch(MODE_SETTING, mode),
    ):
        return await resource_binding.validate_user_can_bind_resource("skill", "dana-skill", caller)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("bind", [_bind_agent, _bind_skill], ids=["agent", "skill"])
class TestBindPrivateResource:
    """Same matrix for agents and skills."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_owner_account(self, bind, mode):
        assert await bind(DANA_ID, _ctx("dana.smith"), mode) is True

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_same_name_other_account(self, bind, mode):
        assert await bind(DANA_ID, _ctx(account_id=OTHER_DANA_ID), mode) is False

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_id_less_caller(self, bind, mode):
        assert await bind(DANA_ID, _ctx(account_id=None), mode) is False

    @pytest.mark.parametrize(
        ("mode", "expected"), [("legacy", True), ("warn", True), ("strict", False)]
    )
    async def test_legacy_record(self, bind, mode, expected):
        assert await bind(None, _ctx(account_id=OTHER_DANA_ID), mode) is expected
