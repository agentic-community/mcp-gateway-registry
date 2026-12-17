"""Issue #2200: accepting new skill content, against a real MongoDB.

Checks what is actually stored: a fresh baseline held for its scan, results
that land only on the baseline they checked, and drift recorded only on the
baseline a read compared against.
"""

import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.repositories.documentdb.skill_repository import DocumentDBSkillRepository
from registry.schemas.skill_models import ContentIntegrity, FileHash, SkillCard
from registry.services.skill_service import SkillService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PATH = "/skills/accept-content-it"
URL = "https://raw.githubusercontent.com/o/r/main/accept-content-it/SKILL.md"
OLD = b"---\nname: accept-content-it\ndescription: old\n---\n"
NEW = b"---\nname: accept-content-it\ndescription: new\n---\n"


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
async def service(mock_settings):
    repo = DocumentDBSkillRepository()
    await repo.delete(PATH)
    old_hash = _hash(OLD)
    await repo.create(
        SkillCard(
            path=PATH,
            name="accept-content-it",
            description="d",
            owner="alice",
            skill_md_url=URL,
            skill_md_raw_url=URL,
            is_enabled=False,
            tags=["content-drifted"],
            content_integrity=ContentIntegrity(
                composite_hash="old-composite",
                file_hashes=[FileHash(path="SKILL.md", sha256=old_hash, size_bytes=len(OLD))],
                drift_detected=True,
                drifted_files=["SKILL.md"],
                scan_status="passed",
            ),
        )
    )
    svc = SkillService()
    svc._repo = repo
    svc._search_repo = AsyncMock()
    yield svc
    await repo.delete(PATH)


async def _accept(
    service: SkillService,
) -> dict[str, bytes]:
    async def fetch_new(*args, **kwargs):
        return NEW

    fetched: dict[str, bytes] = {}
    with (
        patch("registry.services.skill_service._is_safe_url", return_value=True),
        patch(
            "registry.services.skill_service._discover_skill_resources",
            AsyncMock(return_value=None),
        ),
        patch("registry.services.skill_service._fetch_bytes_for_hash", fetch_new),
        patch(
            "registry.services.skill_scanner.skill_scanner_service.get_scan_config",
            return_value=MagicMock(enabled=True, scan_on_registration=True),
        ),
        patch("registry.services.skill_service.settings.skill_update_refetch_enabled", True),
    ):
        await service.update_skill(PATH, {}, accept_new_content=True, fetched_files=fetched)
    return fetched


async def test_accept_stores_a_held_baseline_with_drift_cleared(service) -> None:
    fetched = await _accept(service)

    stored = await service.get_skill(PATH)
    integrity = stored.content_integrity
    assert fetched == {"SKILL.md": NEW}
    assert integrity.file_hashes[0].sha256 == _hash(NEW)
    assert integrity.drift_detected is False
    assert integrity.drifted_files == []
    assert integrity.scan_status == "pending"
    assert "content-drifted" not in stored.tags
    assert stored.is_enabled is False


async def test_scan_result_lands_only_on_its_baseline(service) -> None:
    await _accept(service)
    stored = await service.get_skill(PATH)
    new_composite = stored.content_integrity.composite_hash

    stale = await service.record_scan_outcome(
        PATH, "old-composite", "passed", None, False, False, True
    )
    assert stale is False
    assert (await service.get_skill(PATH)).content_integrity.scan_status == "pending"

    fresh = await service.record_scan_outcome(
        PATH, new_composite, "passed", None, False, False, True
    )
    after = await service.get_skill(PATH)
    assert fresh is True
    assert after.content_integrity.scan_status == "passed"
    assert after.is_enabled is True


async def test_drift_from_a_read_of_the_old_baseline_is_ignored(service) -> None:
    await _accept(service)

    recorded = await service.record_drift(PATH, "old-composite", "SKILL.md")

    assert recorded is False
    assert (await service.get_skill(PATH)).content_integrity.drift_detected is False
