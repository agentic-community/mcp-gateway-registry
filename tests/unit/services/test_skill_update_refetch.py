"""Issue #2200: accept new skill content, and serve only bytes that match the baseline.

Service layer: when an update fetches content again, what a fresh baseline
records, the fetch limits, the byte check on reads, and the writes that are
bound to the baseline they checked.
"""

import hashlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.exceptions import (
    SkillContentDriftError,
    SkillRefreshInProgressError,
    SkillUrlValidationError,
    SkillValidationError,
)
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillResource,
    SkillResourceManifest,
    ToolReference,
)
from registry.services import skill_service
from registry.services.skill_service import (
    CONTENT_DRIFTED_TAG,
    SCAN_STATUS_NOT_SCANNED,
    SCAN_STATUS_PASSED,
    SCAN_STATUS_PENDING,
    SkillService,
    _drop_credentials_on_cross_origin,
    _read_capped_body,
    _scan_in_progress,
    _should_refresh_content,
    _tags_without_drift,
    verify_served_bytes,
)

pytestmark = [pytest.mark.unit]

_RAW_URL = "https://raw.githubusercontent.com/acme/skills/refs/heads/main/skills/pdf/SKILL.md"
_NEW_URL = "https://raw.githubusercontent.com/acme/skills/refs/heads/v2/skills/pdf/SKILL.md"
_SKILL_MD = b"---\nname: pdf\ndescription: Reads PDFs\n---\n# Body\n"
_SKILL_MD_HASH = hashlib.sha256(_SKILL_MD).hexdigest()
_REFETCH = "registry.services.skill_service.settings.skill_update_refetch_enabled"


def _integrity(
    drifted: bool = False,
    composite: str = "c" * 64,
    scan_status: str | None = None,
    scan_started_at: datetime | None = None,
) -> ContentIntegrity:
    return ContentIntegrity(
        composite_hash=composite,
        file_hashes=[FileHash(path="SKILL.md", sha256=_SKILL_MD_HASH, size_bytes=len(_SKILL_MD))],
        drift_detected=drifted,
        drifted_files=["SKILL.md"] if drifted else [],
        scan_status=scan_status,
        scan_started_at=scan_started_at,
    )


def _skill(
    drifted: bool = False,
    enabled: bool = True,
    tags: list[str] | None = None,
    inline: str | None = None,
    integrity: ContentIntegrity | None = None,
) -> SkillCard:
    return SkillCard(
        path="/skills/pdf",
        name="pdf",
        description="d",
        skill_md_url=_RAW_URL,
        skill_md_raw_url=_RAW_URL,
        skill_md_content=inline,
        is_enabled=enabled,
        tags=tags if tags is not None else ([CONTENT_DRIFTED_TAG] if drifted else []),
        content_integrity=integrity or _integrity(drifted=drifted),
    )


def _service(
    existing: SkillCard,
) -> SkillService:
    service = SkillService()
    service._repo = AsyncMock()
    service._search_repo = AsyncMock()
    service._repo.get.return_value = existing
    service._repo.update.side_effect = lambda path, updates: existing
    return service


def _fetch_patches(
    skill_md: bytes = _SKILL_MD,
    scanning: bool = True,
):
    async def fake_fetch(*args, **kwargs):
        return skill_md

    config = MagicMock(enabled=scanning, scan_on_registration=True)
    return (
        patch("registry.services.skill_service._is_safe_url", return_value=True),
        patch(
            "registry.services.skill_service._discover_skill_resources",
            AsyncMock(return_value=None),
        ),
        patch("registry.services.skill_service._fetch_bytes_for_hash", fake_fetch),
        patch(
            "registry.services.skill_scanner.skill_scanner_service.get_scan_config",
            return_value=config,
        ),
    )


class TestShouldRefreshContent:
    def test_changed_url_refetches_without_the_flag(self) -> None:
        assert _should_refresh_content(_skill(), {"skill_md_url": _NEW_URL}, False) is True

    def test_same_url_without_the_flag_does_not_refetch(self) -> None:
        assert _should_refresh_content(_skill(), {"skill_md_url": _RAW_URL}, False) is False

    def test_flag_refetches_at_same_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        assert _should_refresh_content(_skill(), {"skill_md_url": _RAW_URL}, True) is True

    def test_flag_refused_when_setting_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, False)
        with pytest.raises(SkillValidationError, match="turned off"):
            _should_refresh_content(_skill(), {"skill_md_url": _RAW_URL}, True)

    def test_flag_refused_for_inline_skill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        with pytest.raises(SkillValidationError, match="stored in the registry"):
            _should_refresh_content(_skill(inline="---\nname: pdf\n---\n"), {}, True)

    def test_flag_refused_while_a_scan_is_running(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        running = _integrity(scan_status=SCAN_STATUS_PENDING, scan_started_at=datetime.now(UTC))
        with pytest.raises(SkillRefreshInProgressError):
            _should_refresh_content(_skill(integrity=running), {}, True)

    def test_flag_allowed_after_a_lost_scan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        lost = _integrity(
            scan_status=SCAN_STATUS_PENDING,
            scan_started_at=datetime.now(UTC) - timedelta(hours=1),
        )
        assert _should_refresh_content(_skill(integrity=lost), {}, True) is True


class TestScanInProgress:
    def test_naive_timestamp_is_read_as_utc(self) -> None:
        started = datetime.now(UTC).replace(tzinfo=None)
        assert _scan_in_progress(
            _integrity(scan_status=SCAN_STATUS_PENDING, scan_started_at=started)
        )

    def test_finished_scan_is_not_in_progress(self) -> None:
        assert not _scan_in_progress(_integrity(scan_status=SCAN_STATUS_PASSED))


class TestTagsWithoutDrift:
    def test_removes_tag_from_stored_tags(self) -> None:
        assert _tags_without_drift(_skill(tags=["demo", CONTENT_DRIFTED_TAG]), {}) == ["demo"]

    def test_removes_tag_the_request_echoes(self) -> None:
        updates = {"tags": ["new", CONTENT_DRIFTED_TAG]}
        assert _tags_without_drift(_skill(tags=["demo"]), updates) == ["new"]


@pytest.mark.asyncio
class TestAcceptNewContent:
    async def test_saves_a_held_baseline_with_drift_cleared(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_REFETCH, True)
        service = _service(_skill(drifted=True, enabled=False))
        fetched: dict[str, bytes] = {}
        p1, p2, p3, p4 = _fetch_patches()
        with p1, p2, p3, p4:
            await service.update_skill(
                "pdf", {"description": "d"}, accept_new_content=True, fetched_files=fetched
            )

        saved = service._repo.update.call_args.args[1]
        integrity = saved["content_integrity"]
        assert integrity["drift_detected"] is False
        assert integrity["drifted_files"] == []
        assert integrity["scan_status"] == SCAN_STATUS_PENDING
        assert integrity["scan_started_at"] is not None
        assert CONTENT_DRIFTED_TAG not in saved["tags"]
        assert "is_enabled" not in saved
        assert fetched == {"SKILL.md": _SKILL_MD}

    async def test_scanning_off_releases_the_baseline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_REFETCH, True)
        service = _service(_skill(drifted=True, enabled=False))
        p1, p2, p3, p4 = _fetch_patches(scanning=False)
        with p1, p2, p3, p4:
            await service.update_skill("pdf", {}, accept_new_content=True, fetched_files={})

        saved = service._repo.update.call_args.args[1]
        assert saved["content_integrity"]["scan_status"] == SCAN_STATUS_NOT_SCANNED

    async def test_without_the_flag_nothing_is_fetched(self) -> None:
        service = _service(_skill(drifted=True, enabled=False))
        with patch(
            "registry.services.skill_service._refresh_skill_content", AsyncMock()
        ) as refresh:
            await service.update_skill("pdf", {"skill_md_url": _RAW_URL, "description": "x"})

        refresh.assert_not_awaited()
        assert "content_integrity" not in service._repo.update.call_args.args[1]

    async def test_fetch_failure_saves_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        service = _service(_skill(drifted=True, enabled=False))

        async def no_bytes(*args, **kwargs):
            return None

        with (
            patch("registry.services.skill_service._is_safe_url", return_value=True),
            patch(
                "registry.services.skill_service._discover_skill_resources",
                AsyncMock(return_value=None),
            ),
            patch("registry.services.skill_service._fetch_bytes_for_hash", no_bytes),
            pytest.raises(SkillUrlValidationError),
        ):
            await service.update_skill("pdf", {}, accept_new_content=True)

        service._repo.update.assert_not_called()

    async def test_frontmatter_check_applies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_REFETCH, True)
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )
        service = _service(_skill())
        p1, p2, p3, p4 = _fetch_patches(b"---\nname: other\ndescription: d\n---\n")
        with p1, p2, p3, p4, pytest.raises(SkillValidationError):
            await service.update_skill("pdf", {}, accept_new_content=True)

        service._repo.update.assert_not_called()


@pytest.mark.asyncio
class TestListedTools:
    @staticmethod
    async def _accept(
        monkeypatch: pytest.MonkeyPatch,
        before: list[ToolReference],
        listed_before: str,
        listed_now: str,
        updates: dict | None = None,
    ) -> dict:
        monkeypatch.setattr(_REFETCH, True)
        existing = _skill()
        existing.allowed_tools = before
        existing.content_integrity.skill_md_frontmatter = {"allowed-tools": listed_before}
        service = _service(existing)
        skill_md = f"---\nname: pdf\ndescription: d\nallowed-tools: {listed_now}\n---\n# PDF\n"
        p1, p2, p3, p4 = _fetch_patches(skill_md.encode())
        with p1, p2, p3, p4:
            await service.update_skill("pdf", updates or {}, accept_new_content=True)
        return service._repo.update.call_args.args[1]

    async def test_tools_from_the_file_follow_the_new_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = ToolReference(tool_name="old", server_path="/github")
        saved = await self._accept(monkeypatch, [old], "github/old", "github/new")
        assert [t["tool_name"] for t in saved["allowed_tools"]] == ["new"]

    async def test_tools_set_by_hand_are_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        by_hand = ToolReference(tool_name="by_hand", server_path="/github")
        saved = await self._accept(monkeypatch, [by_hand], "github/old", "github/new")
        assert "allowed_tools" not in saved

    async def test_tools_sent_with_the_update_are_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = [{"tool_name": "by_hand", "server_path": "/github"}]
        saved = await self._accept(
            monkeypatch, [], "github/old", "github/new", {"allowed_tools": sent}
        )
        assert saved["allowed_tools"] == sent

    async def test_emptying_tools_set_by_hand_takes_the_new_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        by_hand = ToolReference(tool_name="by_hand", server_path="/github")
        saved = await self._accept(
            monkeypatch, [by_hand], "github/old", "github/new", {"allowed_tools": []}
        )
        assert [t["tool_name"] for t in saved["allowed_tools"]] == ["new"]


@pytest.mark.asyncio
class TestFetchLimits:
    async def test_too_many_files_is_refused_before_fetching(self) -> None:
        manifest = SkillResourceManifest(
            references=[
                SkillResource(path=f"references/{i}.md", type="reference")
                for i in range(skill_service.SKILL_FETCH_MAX_FILES)
            ]
        )
        fetch = AsyncMock()
        with (
            patch("registry.services.skill_service._fetch_bytes_for_hash", fetch),
            pytest.raises(SkillValidationError, match="the limit is"),
        ):
            await skill_service._compute_content_integrity(_RAW_URL, manifest)
        fetch.assert_not_awaited()

    async def test_too_many_bytes_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(skill_service, "SKILL_FETCH_MAX_TOTAL_BYTES", 10)

        async def fake_fetch(*args, **kwargs):
            return _SKILL_MD

        with (
            patch("registry.services.skill_service._fetch_bytes_for_hash", fake_fetch),
            pytest.raises(SkillValidationError, match="add up to"),
        ):
            await skill_service._compute_content_integrity(_RAW_URL, None)

    async def test_large_file_is_refused_while_reading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(skill_service, "SKILL_FETCH_MAX_FILE_BYTES", 8)
        response = httpx.Response(200, content=b"0123456789")
        with pytest.raises(SkillValidationError, match="larger than"):
            await _read_capped_body(response, "SKILL.md")


@pytest.mark.asyncio
class TestCrossOriginRedirect:
    async def test_drops_credentials_on_another_origin(self) -> None:
        first = httpx.Request(
            "GET",
            "https://gitlab.example.com/a/SKILL.md",
            headers={"PRIVATE-TOKEN": "fixture", "X-Api-Key": "fixture", "Accept": "*/*"},
        )
        await _drop_credentials_on_cross_origin(first)
        redirected = httpx.Request(
            "GET",
            "https://cdn.example.net/a/SKILL.md",
            headers=dict(first.headers),
            extensions=first.extensions,
        )
        await _drop_credentials_on_cross_origin(redirected)

        assert "private-token" not in redirected.headers
        assert "x-api-key" not in redirected.headers
        assert redirected.headers["accept"] == "*/*"

    async def test_keeps_credentials_on_the_same_origin(self) -> None:
        first = httpx.Request(
            "GET", "https://gitlab.example.com/a", headers={"PRIVATE-TOKEN": "fixture"}
        )
        await _drop_credentials_on_cross_origin(first)
        same = httpx.Request(
            "GET",
            "https://gitlab.example.com:443/b",
            headers=dict(first.headers),
            extensions=first.extensions,
        )
        await _drop_credentials_on_cross_origin(same)

        assert same.headers["private-token"] == "fixture"

    async def test_port_change_is_another_origin(self) -> None:
        first = httpx.Request("GET", "https://h.example.com/a", headers={"Authorization": "x"})
        await _drop_credentials_on_cross_origin(first)
        other = httpx.Request(
            "GET",
            "https://h.example.com:8443/a",
            headers=dict(first.headers),
            extensions=first.extensions,
        )
        await _drop_credentials_on_cross_origin(other)

        assert "authorization" not in other.headers


@pytest.mark.asyncio
class TestVerifyServedBytes:
    async def test_matching_bytes_pass(self) -> None:
        service = AsyncMock()
        await verify_served_bytes(service, _skill(), "SKILL.md", _SKILL_MD)
        service.record_drift.assert_not_awaited()

    async def test_changed_bytes_record_drift_and_raise(self) -> None:
        service = AsyncMock()
        with pytest.raises(SkillContentDriftError, match="changed since"):
            await verify_served_bytes(service, _skill(), "SKILL.md", b"new bytes")
        service.record_drift.assert_awaited_once_with("/skills/pdf", "c" * 64, "SKILL.md")

    async def test_file_without_fingerprint_is_refused(self) -> None:
        service = AsyncMock()
        with pytest.raises(SkillContentDriftError, match="no fingerprint"):
            await verify_served_bytes(service, _skill(), "scripts/run.sh", b"#!/bin/sh")
        service.record_drift.assert_not_awaited()

    async def test_skill_without_baseline_is_served(self) -> None:
        service = AsyncMock()
        legacy = _skill().model_copy(update={"content_integrity": None})
        await verify_served_bytes(service, legacy, "SKILL.md", b"anything")
        service.record_drift.assert_not_awaited()


@pytest.mark.asyncio
class TestRecordDrift:
    async def test_writes_only_on_the_checked_baseline(self) -> None:
        service = _service(_skill(tags=["current"]))
        service._repo.update_if_baseline = AsyncMock(return_value=True)
        service.toggle_skill = AsyncMock(return_value=True)

        assert await service.record_drift("/skills/pdf", "c" * 64, "SKILL.md") is True

        path, composite, updates = service._repo.update_if_baseline.await_args.args
        assert composite == "c" * 64
        assert updates["content_integrity.drift_detected"] is True
        assert updates["tags"] == ["current", CONTENT_DRIFTED_TAG]
        service.toggle_skill.assert_awaited_once_with("/skills/pdf", enabled=False)

    async def test_newer_baseline_is_left_alone(self) -> None:
        service = _service(_skill())
        service._repo.update_if_baseline = AsyncMock(return_value=False)
        service.toggle_skill = AsyncMock()

        assert await service.record_drift("/skills/pdf", "old" * 21 + "o", "SKILL.md") is False
        service.toggle_skill.assert_not_awaited()


@pytest.mark.asyncio
class TestRecordScanOutcome:
    async def test_result_for_an_older_baseline_is_discarded(self) -> None:
        service = _service(_skill())
        service._repo.update_if_baseline = AsyncMock()
        service.toggle_skill = AsyncMock()

        recorded = await service.record_scan_outcome(
            "/skills/pdf", "d" * 64, SCAN_STATUS_PASSED, None, False, False, True
        )

        assert recorded is False
        service._repo.update_if_baseline.assert_not_awaited()
        service.toggle_skill.assert_not_awaited()

    async def test_pass_clears_pending_tag_and_enables(self) -> None:
        service = _service(_skill(enabled=False, tags=["security-pending", "x"]))
        service._repo.update_if_baseline = AsyncMock(return_value=True)
        service.toggle_skill = AsyncMock(return_value=True)

        await service.record_scan_outcome(
            "/skills/pdf",
            "c" * 64,
            SCAN_STATUS_PASSED,
            {"is_safe": False, "scan_failed": False},
            False,
            False,
            True,
        )

        updates = service._repo.update_if_baseline.await_args.args[2]
        assert updates["content_integrity.scan_status"] == SCAN_STATUS_PASSED
        assert updates["tags"] == ["x"]
        service.toggle_skill.assert_awaited_once_with("/skills/pdf", enabled=True)

    async def test_fail_tags_and_disables(self) -> None:
        service = _service(_skill(tags=["x"]))
        service._repo.update_if_baseline = AsyncMock(return_value=True)
        service.toggle_skill = AsyncMock(return_value=True)

        await service.record_scan_outcome(
            "/skills/pdf", "c" * 64, "failed", None, True, True, False
        )

        updates = service._repo.update_if_baseline.await_args.args[2]
        assert updates["tags"] == ["x", "security-pending"]
        service.toggle_skill.assert_awaited_once_with("/skills/pdf", enabled=False)


@pytest.mark.asyncio
class TestBaselineSync:
    async def test_new_files_hold_the_baseline_for_a_scan(self) -> None:
        manifest = SkillResourceManifest(
            scripts=[SkillResource(path="scripts/run.sh", type="script")]
        )
        skill = _skill().model_copy(update={"resource_manifest": manifest})
        service = _service(skill)
        service.update_skill = AsyncMock()
        new_hash = FileHash(path="scripts/run.sh", sha256="e" * 64, size_bytes=3)
        config = MagicMock(enabled=True, scan_on_registration=True)
        with (
            patch(
                "registry.services.skill_service._hash_resource_files",
                AsyncMock(return_value=([new_hash], [])),
            ),
            patch(
                "registry.services.skill_scanner.skill_scanner_service.get_scan_config",
                return_value=config,
            ),
        ):
            await service.sync_baseline_with_manifest(skill)

        saved = service.update_skill.await_args.args[1]["content_integrity"]
        assert saved["scan_status"] == SCAN_STATUS_PENDING


@pytest.mark.asyncio
class TestReleaseAfterReview:
    """An admin can serve content that failed its scan, bound to that content."""

    async def test_failed_content_is_released_and_recorded(self) -> None:
        skill = _skill(
            enabled=False,
            tags=["security-pending", "x"],
            integrity=_integrity(scan_status="failed"),
        )
        service = _service(skill)
        service._repo.update_if_baseline = AsyncMock(return_value=True)
        service.toggle_skill = AsyncMock(return_value=True)

        released = await service.release_after_review(
            "/skills/pdf", "alice", "Both findings are the documented unzip step."
        )

        assert released is True
        path, composite, updates = service._repo.update_if_baseline.await_args.args
        assert composite == "c" * 64
        assert updates["content_integrity.scan_status"] == "reviewed"
        assert updates["content_integrity.scan_reviewed_by"] == "alice"
        assert updates["content_integrity.scan_review_reason"].startswith("Both findings")
        assert updates["tags"] == ["x"]
        service.toggle_skill.assert_awaited_once_with("/skills/pdf", enabled=True)

    @pytest.mark.parametrize("scan_status", ["pending", "passed", "not_scanned", "reviewed", None])
    async def test_only_failed_content_can_be_released(self, scan_status) -> None:
        service = _service(_skill(integrity=_integrity(scan_status=scan_status)))
        service._repo.update_if_baseline = AsyncMock()

        with pytest.raises(SkillValidationError, match="failed its security scan"):
            await service.release_after_review("/skills/pdf", "alice", "reason long enough")
        service._repo.update_if_baseline.assert_not_awaited()

    async def test_changed_baseline_is_not_released(self) -> None:
        service = _service(_skill(integrity=_integrity(scan_status="failed")))
        service._repo.update_if_baseline = AsyncMock(return_value=False)
        service.toggle_skill = AsyncMock()

        released = await service.release_after_review("/skills/pdf", "alice", "reason long enough")

        assert released is False
        service.toggle_skill.assert_not_awaited()
