"""Unit tests for registry/auth/resource_bind_check.py (Issue #944).

The pre-mint authorization half of resource binding: whether a user may mint a
token bound to a given resource. The claim vocabulary and URL classifier it
builds on are tested in tests/unit/auth/test_resource_binding.py.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from common.auth.resource_binding import ResourceType
from registry.auth import resource_bind_check

pytestmark = [pytest.mark.unit, pytest.mark.auth]


class TestValidateUserCanBindResource:
    @pytest.mark.asyncio
    async def test_admin_can_bind_any_resource(self) -> None:
        result = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server",
            resource_id="/any-server",
            user_context={"is_admin": True},
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_server_allow_when_in_accessible(self) -> None:
        result = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server",
            resource_id="/cloudflare-docs",
            user_context={
                "is_admin": False,
                "accessible_servers": ["cloudflare-docs", "github-docs"],
            },
        )
        assert result is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("grant", ["/journey-mcp", "journey-mcp/"])
    async def test_server_path_grant_allows_exact_binding_only(self, grant: str) -> None:
        context = {"is_admin": False, "accessible_servers": [None, grant]}
        own = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server", resource_id="/journey-mcp/", user_context=context
        )
        other = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server", resource_id="/other-mcp", user_context=context
        )
        assert own is True and other is False

    @pytest.mark.asyncio
    async def test_server_deny_when_not_in_accessible(self) -> None:
        result = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server",
            resource_id="/github-docs",
            user_context={
                "is_admin": False,
                "accessible_servers": ["cloudflare-docs"],
            },
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_server_wildcard_all_allows(self) -> None:
        result = await resource_bind_check.validate_user_can_bind_resource(
            resource_type="server",
            resource_id="/anything",
            user_context={"accessible_servers": ["all"]},
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_virtual_server_checked_against_ui_permission(self) -> None:
        ctx = {
            "is_admin": False,
            "ui_permissions": {"list_virtual_server": ["/virtual/my-agg"]},
        }
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "virtual_server", "virtual/my-agg", ctx
            )
            is True
        )
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "virtual_server", "virtual/other", ctx
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_virtual_server_all_permission(self) -> None:
        ctx = {
            "is_admin": False,
            "ui_permissions": {"list_virtual_server": ["all"]},
        }
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "virtual_server", "virtual/anything", ctx
            )
            is True
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wildcard", ["all", "*"])
    async def test_wildcard_access_consistent_across_types(self, wildcard: str) -> None:
        """Different scope/permission stores have used both ``"all"`` and
        ``"*"`` as the "no restriction" sentinel. All three resource
        types must accept both to avoid denials when one config
        format happens to be used in one place."""
        server_ctx = {"is_admin": False, "accessible_servers": [wildcard]}
        virtual_ctx = {
            "is_admin": False,
            "ui_permissions": {"list_virtual_server": [wildcard]},
        }
        agent_ctx = {
            "is_admin": False,
            "accessible_agents": [wildcard],
            "username": "me",
            "groups": [],
        }
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "server", "anything", server_ctx
            )
            is True
        )
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "virtual_server", "virtual/anything", virtual_ctx
            )
            is True
        )
        # Agent still has to pass the visibility check — mock the service
        # to return a public agent so the wildcard check is what gates.
        from registry.services import agent_service as agent_mod

        fake_agent = MagicMock()
        fake_agent.visibility = "public"
        fake_agent.registered_by = "someone-else"
        fake_agent.allowed_groups = []
        with patch.object(
            agent_mod.agent_service,
            "get_agent_info",
            new=AsyncMock(return_value=fake_agent),
        ):
            assert (
                await resource_bind_check.validate_user_can_bind_resource(
                    "agent", "anything", agent_ctx
                )
                is True
            )

    @pytest.mark.asyncio
    async def test_agent_public_visibility_allowed_when_in_list(self) -> None:
        from registry.services import agent_service as agent_mod

        fake_agent = MagicMock()
        fake_agent.visibility = "public"
        fake_agent.registered_by = "someone-else"
        fake_agent.allowed_groups = []
        with patch.object(
            agent_mod.agent_service,
            "get_agent_info",
            new=AsyncMock(return_value=fake_agent),
        ):
            ctx = {
                "is_admin": False,
                "accessible_agents": ["code-reviewer"],
                "username": "me",
                "groups": [],
            }
            assert (
                await resource_bind_check.validate_user_can_bind_resource(
                    "agent", "code-reviewer", ctx
                )
                is True
            )

    @pytest.mark.asyncio
    async def test_agent_not_in_accessible_denied(self) -> None:
        ctx = {
            "is_admin": False,
            "accessible_agents": ["other-agent"],
            "username": "me",
            "groups": [],
        }
        assert (
            await resource_bind_check.validate_user_can_bind_resource("agent", "code-reviewer", ctx)
            is False
        )

    @pytest.mark.asyncio
    async def test_skill_public_allowed(self) -> None:
        from registry.schemas.skill_models import VisibilityEnum

        fake_skill = MagicMock()
        fake_skill.visibility = VisibilityEnum.PUBLIC
        fake_skill.owner = "someone-else"
        fake_skill.allowed_groups = []
        fake_service = MagicMock()
        fake_service.get_skill = AsyncMock(return_value=fake_skill)
        with patch(
            "registry.services.skill_service.get_skill_service",
            return_value=fake_service,
        ):
            ctx = {"is_admin": False, "username": "me", "groups": []}
            assert (
                await resource_bind_check.validate_user_can_bind_resource(
                    "skill", "python-linter", ctx
                )
                is True
            )

    @pytest.mark.asyncio
    async def test_skill_private_only_owner(self) -> None:
        from registry.schemas.skill_models import VisibilityEnum

        fake_skill = MagicMock()
        fake_skill.visibility = VisibilityEnum.PRIVATE
        fake_skill.owner = "owner-user"
        fake_skill.allowed_groups = []
        fake_service = MagicMock()
        fake_service.get_skill = AsyncMock(return_value=fake_skill)
        with patch(
            "registry.services.skill_service.get_skill_service",
            return_value=fake_service,
        ):
            owner_ctx = {"is_admin": False, "username": "owner-user", "groups": []}
            stranger_ctx = {"is_admin": False, "username": "stranger", "groups": []}
            assert (
                await resource_bind_check.validate_user_can_bind_resource(
                    "skill", "/my-skill", owner_ctx
                )
                is True
            )
            assert (
                await resource_bind_check.validate_user_can_bind_resource(
                    "skill", "/my-skill", stranger_ctx
                )
                is False
            )

    @pytest.mark.asyncio
    async def test_unknown_resource_type_rejected(self) -> None:
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                "totally-unknown", "foo", {"is_admin": True}
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_accepts_enum_or_string(self) -> None:
        ctx = {"is_admin": False, "accessible_servers": ["foo"]}
        # Same input, once as enum, once as string — both must behave
        # identically.
        assert (
            await resource_bind_check.validate_user_can_bind_resource(
                ResourceType.SERVER, "foo", ctx
            )
            is True
        )
        assert (
            await resource_bind_check.validate_user_can_bind_resource("server", "foo", ctx) is True
        )

    @pytest.mark.asyncio
    async def test_agent_lookup_timeout_denies_bind(self) -> None:
        """If the DB hangs on get_agent_info, the mint request must not
        hang indefinitely — we bound the lookup with asyncio.wait_for
        and a timeout treats the bind as denied (fail-closed)."""
        import asyncio as _asyncio

        async def _hang(*_a, **_k):
            await _asyncio.sleep(10)

        from registry.services import agent_service as agent_mod

        ctx = {
            "is_admin": False,
            "accessible_agents": ["code-reviewer"],
            "username": "me",
            "groups": [],
        }
        with (
            patch.object(agent_mod.agent_service, "get_agent_info", new=_hang),
            patch.object(resource_bind_check, "_BIND_CHECK_LOOKUP_TIMEOUT_SECONDS", 0.05),
        ):
            result = await resource_bind_check.validate_user_can_bind_resource(
                "agent", "code-reviewer", ctx
            )
        assert result is False

    @pytest.mark.asyncio
    async def test_skill_lookup_timeout_denies_bind(self) -> None:
        import asyncio as _asyncio

        async def _hang(*_a, **_k):
            await _asyncio.sleep(10)

        fake_service = MagicMock()
        fake_service.get_skill = _hang
        ctx = {"is_admin": False, "username": "me", "groups": []}
        with (
            patch(
                "registry.services.skill_service.get_skill_service",
                return_value=fake_service,
            ),
            patch.object(resource_bind_check, "_BIND_CHECK_LOOKUP_TIMEOUT_SECONDS", 0.05),
        ):
            result = await resource_bind_check.validate_user_can_bind_resource(
                "skill", "python-linter", ctx
            )
        assert result is False
