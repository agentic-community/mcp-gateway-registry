"""Issue #2200: the content route serves only approved, scanned bytes.

A read returns bytes only when the skill is not drifted, its baseline's scan
is not pending or failed, it is enabled (or the reader owns it or is an
admin), and the fetched bytes match the baseline.
"""

import asyncio
import hashlib
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException

from registry.api.skill_routes import (
    _refuse_held_content,
    get_skill_content,
)
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillResource,
    SkillResourceManifest,
)

pytestmark = [pytest.mark.unit]

SKILL_PATH = "/skills/pdf"
SKILL_MD = b"---\nname: pdf\n---\n# Body\n"
SCRIPT = b"#!/bin/sh\necho ok\n"
OWNER = {"username": "alice", "is_admin": False}
READER = {"username": "bob", "is_admin": False}


def _skill(
    scan_status: str | None = "passed",
    enabled: bool = True,
    hashed_paths: tuple[str, ...] = ("SKILL.md", "scripts/run.sh"),
) -> SkillCard:
    hashes = {"SKILL.md": SKILL_MD, "scripts/run.sh": SCRIPT}
    return SkillCard(
        path=SKILL_PATH,
        name="pdf",
        description="d",
        skill_md_url="https://raw.githubusercontent.com/o/r/main/pdf/SKILL.md",
        skill_md_raw_url="https://raw.githubusercontent.com/o/r/main/pdf/SKILL.md",
        owner="alice",
        is_enabled=enabled,
        health_status="healthy",
        resource_manifest=SkillResourceManifest(
            scripts=[SkillResource(path="scripts/run.sh", type="script")]
        ),
        content_integrity=ContentIntegrity(
            composite_hash="c" * 64,
            file_hashes=[
                FileHash(path=p, sha256=hashlib.sha256(hashes[p]).hexdigest(), size_bytes=1)
                for p in hashed_paths
            ],
            scan_status=scan_status,
        ),
    )


async def _read(
    skill: SkillCard,
    served: bytes,
    user: dict = READER,
    resource: str | None = None,
) -> tuple[int, dict | None, Mock]:
    service = Mock()
    service.get_skill = AsyncMock(return_value=skill)
    service.record_drift = AsyncMock(return_value=True)
    service.update_skill = AsyncMock()
    service.record_skill_health = AsyncMock()
    fetch = AsyncMock(return_value=httpx.Response(200, content=served))
    with (
        patch("registry.api.skill_routes.get_skill_service", return_value=service),
        patch("registry.api.skill_routes._user_can_access_skill", return_value=True),
        patch("registry.api.skill_routes._fetch_authenticated_content", new=fetch),
    ):
        try:
            body = await get_skill_content(
                user_context=user,
                skill_path=SKILL_PATH,
                resource=resource,
                include_frontmatter=False,
                encoding="text",
            )
            status_code = 200
        except HTTPException as exc:
            body, status_code = None, exc.status_code
        await asyncio.sleep(0)
    return status_code, body, service


class TestRefuseHeldContent:
    @pytest.mark.parametrize("scan_status", ["pending", "failed"])
    def test_held_content_is_refused_even_to_the_owner(self, scan_status: str) -> None:
        with pytest.raises(HTTPException) as err:
            _refuse_held_content(_skill(scan_status=scan_status), {"is_admin": True})
        assert err.value.status_code == 409

    @pytest.mark.parametrize("scan_status", ["passed", "not_scanned", None])
    def test_released_content_is_served(self, scan_status: str | None) -> None:
        _refuse_held_content(_skill(scan_status=scan_status), READER)

    def test_disabled_skill_is_refused_to_others(self) -> None:
        with pytest.raises(HTTPException) as err:
            _refuse_held_content(_skill(enabled=False), READER)
        assert err.value.status_code == 403

    def test_disabled_skill_is_served_to_its_owner(self) -> None:
        _refuse_held_content(_skill(enabled=False), OWNER)

    def test_disabled_skill_is_served_to_an_admin(self) -> None:
        _refuse_held_content(_skill(enabled=False), {"username": "root", "is_admin": True})


@pytest.mark.asyncio
class TestServedBytes:
    async def test_matching_skill_md_is_served(self) -> None:
        status_code, body, service = await _read(_skill(), SKILL_MD)
        assert status_code == 200
        assert body["content"] == SKILL_MD.decode()
        service.record_drift.assert_not_awaited()

    async def test_changed_skill_md_is_refused_and_recorded(self) -> None:
        status_code, body, service = await _read(_skill(), b"---\nname: pdf\n---\nevil\n")
        assert status_code == 409
        assert body is None
        service.record_drift.assert_awaited_once_with(SKILL_PATH, "c" * 64, "SKILL.md")

    async def test_changed_resource_is_refused(self) -> None:
        status_code, _, service = await _read(_skill(), b"rm -rf /", resource="scripts/run.sh")
        assert status_code == 409
        service.record_drift.assert_awaited_once_with(SKILL_PATH, "c" * 64, "scripts/run.sh")

    async def test_resource_without_fingerprint_is_refused(self) -> None:
        skill = _skill(hashed_paths=("SKILL.md",))
        status_code, _, service = await _read(skill, SCRIPT, resource="scripts/run.sh")
        assert status_code == 409
        service.record_drift.assert_not_awaited()

    async def test_pending_scan_is_refused_before_fetching(self) -> None:
        status_code, _, _ = await _read(_skill(scan_status="pending"), SKILL_MD)
        assert status_code == 409

    async def test_disabled_skill_is_refused_to_a_reader(self) -> None:
        status_code, _, _ = await _read(_skill(enabled=False), SKILL_MD)
        assert status_code == 403


class TestReviewedContent:
    def test_reviewed_content_is_served(self) -> None:
        _refuse_held_content(_skill(scan_status="reviewed"), READER)
