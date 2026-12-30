"""The skill tools route runs the availability check for the calling user.

The check reads every server and limits its answer to what the caller can
see, so the route passes it the caller's context.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from registry.api.skill_routes import get_skill_tools
from registry.schemas.skill_models import ToolValidationResult

SKILL_PATH: str = "/skills/pdf"


@pytest.mark.asyncio
async def test_route_passes_the_caller_to_the_availability_check():
    caller = {"username": "alice", "is_admin": False, "accessible_servers": ["public"]}
    skill = SimpleNamespace(path=SKILL_PATH)
    skill_service = Mock(get_skill=AsyncMock(return_value=skill))
    result = ToolValidationResult(
        all_available=True, missing_tools=[], available_tools=[], mcp_servers_required=[]
    )
    tool_service = Mock(validate_tools_available=AsyncMock(return_value=result))

    with (
        patch("registry.api.skill_routes.get_skill_service", return_value=skill_service),
        patch("registry.api.skill_routes._user_can_read_skill", return_value=True),
        patch(
            "registry.api.skill_routes.get_tool_validation_service",
            return_value=tool_service,
        ),
    ):
        await get_skill_tools(user_context=caller, skill_path="pdf")

    tool_service.validate_tools_available.assert_awaited_once_with(skill, user_context=caller)
