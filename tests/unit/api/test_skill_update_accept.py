"""Issue #2200: PUT /api/skills/{path} with accept_new_content, and the rules around it.

Route layer: the flag is never stored, server-set tags survive a PUT, a
credential stays with its host, and freshly fetched content is scanned
before a drift-disabled skill is enabled again.
"""

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from registry.api import skill_routes
from registry.exceptions import SkillRefreshInProgressError, SkillValidationError
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillRegistrationRequest,
)

pytestmark = [pytest.mark.unit]

URL = "https://raw.githubusercontent.com/o/r/main/pdf/SKILL.md"
OTHER_HOST_URL = "https://gitlab.example.com/o/r/-/raw/main/pdf/SKILL.md"
OWNER = {"username": "alice", "is_admin": False, "ui_permissions": {"modify_skill": ["all"]}}


def _skill(
    drifted: bool = False,
    enabled: bool = True,
    tags: list[str] | None = None,
    credential: str | None = None,
    scan_status: str | None = None,
) -> SkillCard:
    return SkillCard(
        path="/skills/pdf",
        name="pdf",
        description="d",
        owner="alice",
        skill_md_url=URL,
        skill_md_raw_url=URL,
        is_enabled=enabled,
        tags=tags or [],
        auth_scheme="bearer" if credential else "none",
        auth_credential_encrypted=credential,
        content_integrity=ContentIntegrity(
            composite_hash="c" * 64,
            file_hashes=[FileHash(path="SKILL.md", sha256="a" * 64, size_bytes=1)],
            drift_detected=drifted,
            scan_status=scan_status,
        ),
    )


class TestKeepServerManagedTags:
    def test_put_cannot_drop_security_pending(self) -> None:
        updates = {"tags": ["mine"]}
        skill_routes._keep_server_managed_tags(_skill(tags=["security-pending"]), updates)
        assert updates["tags"] == ["mine", "security-pending"]

    def test_put_cannot_drop_the_drift_tag(self) -> None:
        updates = {"tags": []}
        skill_routes._keep_server_managed_tags(_skill(tags=["content-drifted"]), updates)
        assert updates["tags"] == ["content-drifted"]

    def test_put_without_tags_is_left_alone(self) -> None:
        updates: dict = {}
        skill_routes._keep_server_managed_tags(_skill(tags=["security-pending"]), updates)
        assert "tags" not in updates


class TestClearCredentialOnHostChange:
    def test_new_host_clears_the_credential(self) -> None:
        updates = {"skill_md_url": OTHER_HOST_URL}
        skill_routes._clear_credential_on_host_change(_skill(credential="enc"), updates)
        assert updates["auth_credential_encrypted"] is None
        assert updates["auth_header_name"] is None

    def test_same_host_keeps_the_credential(self) -> None:
        updates = {"skill_md_url": URL.replace("main", "v2")}
        skill_routes._clear_credential_on_host_change(_skill(credential="enc"), updates)
        assert "auth_credential_encrypted" not in updates

    def test_a_credential_sent_with_the_url_is_kept(self) -> None:
        updates = {"skill_md_url": OTHER_HOST_URL, "auth_credential_encrypted": "new"}
        skill_routes._clear_credential_on_host_change(_skill(credential="enc"), updates)
        assert updates["auth_credential_encrypted"] == "new"


@pytest.mark.asyncio
class TestAfterContentRefresh:
    async def _run(
        self,
        existing: SkillCard,
        scan_status: str,
        may_toggle: bool,
    ) -> tuple[MagicMock, AsyncMock]:
        updated = existing.model_copy(
            update={
                "content_integrity": existing.content_integrity.model_copy(
                    update={"scan_status": scan_status, "drift_detected": False}
                )
            }
        )
        service = AsyncMock()
        scan = AsyncMock()
        with (
            patch.object(skill_routes, "_run_in_background") as background,
            patch.object(skill_routes, "scan_fetched_content", scan),
            patch.object(skill_routes, "_user_can_modify_skill", return_value=may_toggle),
        ):
            await skill_routes._after_content_refresh(
                existing, updated, {"SKILL.md": b"x"}, OWNER, service
            )
            for call in background.call_args_list:
                await call.args[0]
        return scan, service

    async def test_drift_disabled_skill_is_reenabled_after_its_scan(self) -> None:
        scan, _ = await self._run(_skill(drifted=True, enabled=False), "pending", True)
        assert scan.await_args.args[2] == "c" * 64
        assert scan.await_args.args[4] is True

    async def test_no_toggle_permission_means_no_reenable(self) -> None:
        scan, _ = await self._run(_skill(drifted=True, enabled=False), "pending", False)
        assert scan.await_args.args[4] is False

    async def test_skill_disabled_by_hand_is_not_reenabled(self) -> None:
        scan, _ = await self._run(_skill(drifted=False, enabled=False), "pending", True)
        assert scan.await_args.args[4] is False

    async def test_scanning_off_reenables_at_once(self) -> None:
        scan, service = await self._run(_skill(drifted=True, enabled=False), "not_scanned", True)
        scan.assert_not_awaited()
        service.toggle_skill.assert_awaited_once_with("/skills/pdf", enabled=True)

    async def test_scanning_off_without_toggle_permission_leaves_it_off(self) -> None:
        _, service = await self._run(_skill(drifted=True, enabled=False), "not_scanned", False)
        service.toggle_skill.assert_not_awaited()


@pytest.mark.asyncio
class TestUpdateRoute:
    async def _put(
        self,
        body: dict,
        update_effect=None,
    ) -> tuple[AsyncMock, MagicMock]:
        existing = _skill(drifted=True, enabled=False)
        service = MagicMock()
        service.get_skill = AsyncMock(return_value=existing)
        service.update_skill = AsyncMock(
            side_effect=update_effect, return_value=existing if update_effect is None else None
        )
        request = SkillRegistrationRequest(name="pdf", description="d", skill_md_url=URL, **body)
        http = Request({"type": "http", "method": "PUT", "path": "/api/skills/pdf", "headers": []})
        with (
            patch.object(skill_routes, "get_skill_service", return_value=service),
            patch.object(
                skill_routes,
                "check_registration_gate",
                AsyncMock(return_value=SimpleNamespace(allowed=True)),
            ),
            patch.object(skill_routes, "_user_can_modify_skill", return_value=True),
            patch.object(skill_routes, "_after_content_refresh", AsyncMock()) as after,
        ):
            await skill_routes.update_skill(http, request, OWNER, "pdf")
        return service.update_skill, after

    async def test_flag_reaches_the_service_and_is_not_stored(self) -> None:
        update, _ = await self._put({"accept_new_content": True})
        call = update.await_args
        assert call.kwargs["accept_new_content"] is True
        assert "accept_new_content" not in call.args[1]

    async def test_without_the_flag_the_service_is_told_so(self) -> None:
        update, _ = await self._put({})
        assert update.await_args.kwargs["accept_new_content"] is False

    async def test_fetched_content_is_handed_to_the_scan(self) -> None:
        async def fill(path, updates, **kwargs):
            kwargs["fetched_files"]["SKILL.md"] = b"x"
            return _skill()

        _, after = await self._put({"accept_new_content": True}, update_effect=fill)
        assert after.await_args.args[2] == {"SKILL.md": b"x"}

    async def test_scan_in_progress_is_409(self) -> None:
        async def busy(path, updates, **kwargs):
            raise SkillRefreshInProgressError("/skills/pdf")

        with pytest.raises(HTTPException) as err:
            await self._put({"accept_new_content": True}, update_effect=busy)
        assert err.value.status_code == 409

    async def test_setting_off_is_400(self) -> None:
        async def off(path, updates, **kwargs):
            raise SkillValidationError("Accepting new content is turned off")

        with pytest.raises(HTTPException) as err:
            await self._put({"accept_new_content": True}, update_effect=off)
        assert err.value.status_code == 400


@pytest.mark.asyncio
class TestRescan:
    async def test_changed_content_is_refused_and_recorded(self) -> None:
        skill = _skill()
        service = AsyncMock()
        service.fetch_baseline_files = AsyncMock(return_value=({"SKILL.md": b"new"}, "d" * 64))
        with pytest.raises(HTTPException) as err:
            await skill_routes._rescan_current_baseline(skill, service)
        assert err.value.status_code == 409
        service.record_drift.assert_awaited_once_with("/skills/pdf", "c" * 64, "SKILL.md")
        service.hold_baseline_for_scan.assert_not_awaited()

    async def test_one_changed_file_is_caught_when_the_composite_matches(self) -> None:
        skill = _skill()
        service = AsyncMock()
        service.fetch_baseline_files = AsyncMock(return_value=({"SKILL.md": b"edited"}, "c" * 64))
        with pytest.raises(HTTPException) as err:
            await skill_routes._rescan_current_baseline(skill, service)
        assert err.value.status_code == 409
        service.record_drift.assert_awaited_once_with("/skills/pdf", "c" * 64, "SKILL.md")

    async def test_unchanged_content_is_scanned_as_fetched(self) -> None:
        skill = _skill()
        service = AsyncMock()
        same = b"same"
        skill.content_integrity.file_hashes[0].sha256 = hashlib.sha256(same).hexdigest()
        service.fetch_baseline_files = AsyncMock(return_value=({"SKILL.md": same}, "c" * 64))
        scan = AsyncMock(return_value=SimpleNamespace(model_dump=lambda: {"is_safe": True}))
        with patch.object(skill_routes, "scan_fetched_content", scan):
            result = await skill_routes._rescan_current_baseline(skill, service)
        service.hold_baseline_for_scan.assert_awaited_once_with("/skills/pdf", "c" * 64)
        assert scan.await_args.args[1] == {"SKILL.md": b"same"}
        assert result.model_dump() == {"is_safe": True}


@pytest.mark.asyncio
class TestReleaseReviewedRoute:
    async def _post(
        self,
        user: dict,
        release_effect=None,
        released: bool = True,
    ):
        from registry.schemas.skill_models import SkillReleaseReviewedRequest

        service = MagicMock()
        service.get_skill = AsyncMock(return_value=_skill(scan_status="failed"))
        service.release_after_review = AsyncMock(side_effect=release_effect, return_value=released)
        http = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/skills/pdf/release-reviewed",
                "headers": [],
            }
        )
        body = SkillReleaseReviewedRequest(reason="Both findings are the documented unzip step.")
        with patch.object(skill_routes, "get_skill_service", return_value=service):
            result = await skill_routes.release_reviewed_skill(http, body, user, "pdf")
        return result, service

    async def test_non_admin_is_refused(self) -> None:
        with pytest.raises(HTTPException) as err:
            await self._post(OWNER)
        assert err.value.status_code == 403

    async def test_admin_releases_with_their_name(self) -> None:
        result, service = await self._post({"username": "root", "is_admin": True})
        assert result["scan_status"] == "reviewed"
        assert service.release_after_review.await_args.args[1] == "root"

    async def test_content_that_did_not_fail_is_409(self) -> None:
        with pytest.raises(HTTPException) as err:
            await self._post(
                {"username": "root", "is_admin": True},
                release_effect=SkillValidationError("Only content that failed its security scan"),
            )
        assert err.value.status_code == 409

    async def test_changed_content_is_409(self) -> None:
        with pytest.raises(HTTPException) as err:
            await self._post({"username": "root", "is_admin": True}, released=False)
        assert err.value.status_code == 409

    def test_reason_must_be_given(self) -> None:
        from pydantic import ValidationError

        from registry.schemas.skill_models import SkillReleaseReviewedRequest

        with pytest.raises(ValidationError):
            SkillReleaseReviewedRequest(reason="short")
