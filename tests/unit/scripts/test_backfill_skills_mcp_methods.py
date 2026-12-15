"""Unit tests for scripts/backfill-skills-mcp-methods.py (issue #1989).

The backfill adds skills/list and skills/get to every server_access entry that
grants resources/read, leaves wildcard entries alone, writes with a
compare-and-set, and never writes on a dry run.
"""

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "backfill-skills-mcp-methods.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("backfill_skills_mcp_methods", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


READ_ENTRY = {
    "server": "/airegistry-tools/",
    "methods": ["initialize", "resources/read"],
    "tools": ["*"],
}
TOOLS_ONLY = {"server": "other", "methods": ["initialize", "tools/call"], "tools": ["*"]}
WILDCARD = {"server": "*", "methods": ["all"], "tools": ["*"]}


@pytest.mark.unit
class TestRule:
    def test_adds_methods_next_to_resources_read(self):
        module = _load_module()
        updated, changed = module._with_skills_methods([READ_ENTRY, TOOLS_ONLY])
        assert updated[0]["methods"][-2:] == ["skills/list", "skills/get"]
        assert updated[1] == TOOLS_ONLY
        assert changed == ["/airegistry-tools/"]

    def test_leaves_wildcard_alone(self):
        module = _load_module()
        updated, changed = module._with_skills_methods(
            [WILDCARD, {**READ_ENTRY, "methods": ["*", "resources/read"]}]
        )
        assert changed == []

    def test_idempotent(self):
        module = _load_module()
        once, _ = module._with_skills_methods([READ_ENTRY])
        twice, changed = module._with_skills_methods(once)
        assert changed == [] and twice == once

    def test_does_not_modify_input(self):
        module = _load_module()
        original = [dict(READ_ENTRY, methods=list(READ_ENTRY["methods"]))]
        module._with_skills_methods(original)
        assert original[0]["methods"] == READ_ENTRY["methods"]


@pytest.mark.unit
@pytest.mark.asyncio
class TestRun:
    async def _run(self, dry_run, replace_result=True):
        module = _load_module()
        repo = MagicMock()
        repo.list_server_access = AsyncMock(
            return_value={"team": [READ_ENTRY], "ops": [TOOLS_ONLY]}
        )
        repo.replace_server_access = AsyncMock(return_value=replace_result)
        reload = AsyncMock(return_value=True)
        with (
            patch("registry.repositories.factory.get_scope_repository", return_value=repo),
            patch("registry.services.scope_service.trigger_auth_server_reload", reload),
        ):
            summary = await module._run_backfill(dry_run=dry_run)
        return summary, repo, reload

    async def test_dry_run_writes_nothing(self):
        summary, repo, reload = await self._run(dry_run=True)
        assert summary["groups_changed"] == 1
        repo.replace_server_access.assert_not_awaited()
        reload.assert_not_awaited()

    async def test_apply_writes_with_compare_and_set_then_reloads(self):
        summary, repo, reload = await self._run(dry_run=False)
        group, expected, new = repo.replace_server_access.await_args.args
        assert group == "team" and expected == [READ_ENTRY]
        assert "skills/list" in new[0]["methods"]
        reload.assert_awaited_once()

    async def test_conflict_is_counted_not_overwritten(self):
        summary, _, reload = await self._run(dry_run=False, replace_result=False)
        assert summary["groups_conflicted"] == 1 and summary["groups_changed"] == 0
        reload.assert_not_awaited()
