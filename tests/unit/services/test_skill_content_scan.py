"""Issue #2200: the skill scan reads the exact fingerprinted bytes, every file included."""

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.schemas.skill_models import SkillCard
from registry.services import skill_content_scan
from registry.services.skill_content_scan import (
    _safe_relative_path,
    _scan_status_for,
    _write_scan_folder,
    scan_fetched_content,
)

pytestmark = [pytest.mark.unit]

_FILES: dict[str, bytes] = {
    "SKILL.md": b"---\nname: pdf\n---\n",
    "scripts/install.sh": b"#!/bin/sh\necho hi\n",
    "references/deep/guide.md": b"\xff\x00 binary-ish",
}


def _skill() -> SkillCard:
    return SkillCard(
        path="/skills/pdf",
        name="pdf",
        description="d",
        skill_md_url="https://example.com/skills/pdf/SKILL.md",
    )


class TestSafeRelativePath:
    @pytest.mark.parametrize(
        "rel_path",
        ["", "/etc/passwd", "../x", "a/../../x", "a/./b", "a\\b", "a\x00b", "a//b"],
    )
    def test_refuses_unsafe_paths(self, rel_path: str) -> None:
        with pytest.raises(ValueError, match="Unsafe file path"):
            _safe_relative_path(rel_path)

    def test_accepts_nested_relative_path(self) -> None:
        assert str(_safe_relative_path("references/deep/guide.md")) == "references/deep/guide.md"


class TestWriteScanFolder:
    def test_writes_every_file_byte_for_byte(self) -> None:
        folder = Path(_write_scan_folder(_FILES))
        try:
            for rel, content in _FILES.items():
                assert (folder / rel).read_bytes() == content
            assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700
        finally:
            import shutil

            shutil.rmtree(folder)

    def test_unsafe_path_writes_nothing(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        with pytest.raises(ValueError):
            _write_scan_folder({"SKILL.md": b"x", "../escape.sh": b"y"})
        assert list(tmp_path.iterdir()) == []


class TestScanStatusFor:
    def test_safe_result_passes(self) -> None:
        assert _scan_status_for(SimpleNamespace(is_safe=True, scan_failed=False), False) == "passed"

    def test_unsafe_result_fails(self) -> None:
        assert (
            _scan_status_for(SimpleNamespace(is_safe=False, scan_failed=False), False) == "failed"
        )

    def test_scan_error_releases_by_default(self) -> None:
        result = SimpleNamespace(is_safe=False, scan_failed=True)
        assert _scan_status_for(result, False) == "not_scanned"

    def test_scan_error_holds_when_fail_closed(self) -> None:
        result = SimpleNamespace(is_safe=False, scan_failed=True)
        assert _scan_status_for(result, True) == "failed"

    def test_unprepared_scan_follows_the_same_rule(self) -> None:
        assert _scan_status_for(None, False) == "not_scanned"
        assert _scan_status_for(None, True) == "failed"


@pytest.mark.asyncio
class TestScanFetchedContent:
    async def _run(
        self,
        is_safe: bool,
        reenable: bool,
        block_unsafe: bool = True,
    ):
        seen: dict[str, dict[str, bytes]] = {}

        async def fake_scan(skill_path: str, skill_content_path: str):
            root = Path(skill_content_path)
            seen["files"] = {
                str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
            }
            seen["folder"] = skill_content_path
            return SimpleNamespace(is_safe=is_safe, scan_failed=False)

        scanner = MagicMock()
        scanner.get_scan_config.return_value = SimpleNamespace(
            block_on_scan_failure=False,
            block_unsafe_skills=block_unsafe,
            add_security_pending_tag=True,
        )
        scanner.get_scan_result = AsyncMock(return_value={"is_safe": False})
        scanner.scan_skill = AsyncMock(side_effect=fake_scan)
        service = AsyncMock()
        service.record_scan_outcome = AsyncMock(return_value=True)
        with (
            patch.object(skill_content_scan, "skill_scanner_service", scanner),
            patch.object(skill_content_scan, "fire_scan_complete_event") as event,
        ):
            await scan_fetched_content(_skill(), _FILES, "c" * 64, service, reenable)
        return seen, service, event

    async def test_scanner_reads_every_fetched_file(self) -> None:
        seen, _, _ = await self._run(is_safe=True, reenable=False)
        assert seen["files"] == _FILES
        assert not Path(seen["folder"]).exists()

    async def test_pass_records_release_and_reenable(self) -> None:
        _, service, _ = await self._run(is_safe=True, reenable=True)
        args = service.record_scan_outcome.await_args
        assert args.args[:3] == ("/skills/pdf", "c" * 64, "passed")
        assert args.kwargs == {"add_pending_tag": False, "disable": False, "enable": True}

    async def test_fail_records_hold_tag_and_disable(self) -> None:
        _, service, event = await self._run(is_safe=False, reenable=True)
        args = service.record_scan_outcome.await_args
        assert args.args[2] == "failed"
        assert args.kwargs == {"add_pending_tag": True, "disable": True, "enable": False}
        assert event.call_args.kwargs["auto_disabled"] is True

    async def test_fail_without_blocking_does_not_disable(self) -> None:
        _, service, _ = await self._run(is_safe=False, reenable=False, block_unsafe=False)
        assert service.record_scan_outcome.await_args.kwargs["disable"] is False
