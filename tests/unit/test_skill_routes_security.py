"""
Tests for skill security scan API endpoints and registration integration.

# Feature: skill-scanner-integration
# Property 4: Unsafe skill disabling and tagging

**Validates: Requirements 4.2, 4.3, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 4.5, 8.4**
"""

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.requests import Request

from registry.api import skill_routes
from registry.exceptions import (
    AssetIdConflictError,
    SkillAlreadyExistsError,
    SkillUrlValidationError,
)
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillRegistrationRequest,
)
from registry.schemas.skill_security import SkillSecurityScanResult
from registry.services import skill_service
from registry.utils.credential_encryption import encrypt_credential

VALID_ANALYZERS = ["static", "behavioral", "llm", "meta", "virustotal", "ai-defense"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_skill(path="/test-skill", tags=None, skill_md_url="https://example.com/SKILL.md"):
    """Create a mock SkillCard."""
    mock = MagicMock()
    mock.path = path
    mock.name = "test-skill"
    mock.tags = tags or []
    mock.skill_md_url = skill_md_url
    mock.skill_md_raw_url = None
    mock.visibility = "public"
    mock.owner = "testuser"
    mock.allowed_groups = []
    return mock


def _make_unsafe_scan_result(skill_path, critical=1, high=1):
    """Create an unsafe SkillSecurityScanResult."""
    return SkillSecurityScanResult(
        skill_path=skill_path,
        scan_timestamp="2026-02-16T10:00:00Z",
        is_safe=False,
        critical_issues=critical,
        high_severity=high,
        analyzers_used=["static"],
        raw_output={},
        scan_failed=False,
    )


def _make_safe_scan_result(skill_path):
    """Create a safe SkillSecurityScanResult."""
    return SkillSecurityScanResult(
        skill_path=skill_path,
        scan_timestamp="2026-02-16T10:00:00Z",
        is_safe=True,
        critical_issues=0,
        high_severity=0,
        analyzers_used=["static"],
        raw_output={},
        scan_failed=False,
    )


# ---------------------------------------------------------------------------
# Property 4: Unsafe skill disabling and tagging
# ---------------------------------------------------------------------------


def _unsafe_result_strategy():
    """Strategy for generating unsafe scan results."""
    return st.builds(
        SkillSecurityScanResult,
        skill_path=st.from_regex(r"/[a-z][a-z0-9\-]{0,20}", fullmatch=True),
        scan_timestamp=st.just("2026-02-16T10:00:00Z"),
        is_safe=st.just(False),
        critical_issues=st.integers(min_value=0, max_value=10),
        high_severity=st.integers(min_value=1, max_value=10),
        analyzers_used=st.just(["static"]),
        raw_output=st.just({}),
        scan_failed=st.just(False),
    )


class TestUnsafeSkillDisablingAndTagging:
    """Property 4: Unsafe skill disabling and tagging."""

    @given(scan_result=_unsafe_result_strategy())
    @settings(max_examples=50)
    @pytest.mark.asyncio
    async def test_unsafe_skill_disabled_and_tagged(self, scan_result):
        """When scan is unsafe and blocking is enabled, skill is disabled and tagged."""
        from registry.api.skill_routes import _perform_skill_security_scan_on_registration

        mock_skill = _make_mock_skill(path=scan_result.skill_path)
        mock_service = AsyncMock()
        mock_service.toggle_skill = AsyncMock()
        mock_service.update_skill = AsyncMock()

        mock_config = MagicMock()
        mock_config.enabled = True
        mock_config.scan_on_registration = True
        mock_config.block_unsafe_skills = True
        mock_config.add_security_pending_tag = True

        mock_scanner = MagicMock()
        mock_scanner.get_scan_config.return_value = mock_config
        mock_scanner.scan_skill = AsyncMock(return_value=scan_result)

        with patch(
            "registry.services.skill_scanner.skill_scanner_service",
            mock_scanner,
        ):
            await _perform_skill_security_scan_on_registration(mock_skill, mock_service)

        mock_service.toggle_skill.assert_called_once_with(scan_result.skill_path, enabled=False)
        mock_service.update_skill.assert_called_once()
        call_args = mock_service.update_skill.call_args
        assert "security-pending" in call_args[0][1]["tags"]


# ---------------------------------------------------------------------------
# Unit tests for API endpoints
# ---------------------------------------------------------------------------


class TestGetSkillSecurityScan:
    """Tests for GET /api/skills/{path}/security-scan."""

    @pytest.mark.asyncio
    async def test_returns_scan_result_when_exists(self):
        """Returns scan result for a skill with existing scan data."""
        from registry.api.skill_routes import get_skill_security_scan

        mock_skill = _make_mock_skill()
        mock_result = {"skill_path": "/test-skill", "is_safe": True}

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=mock_skill)

        mock_scanner = MagicMock()
        mock_scanner.get_scan_result = AsyncMock(return_value=mock_result)

        user_context = {"is_admin": True, "username": "admin", "groups": []}

        with (
            patch("registry.api.skill_routes.get_skill_service", return_value=mock_service),
            patch("registry.services.skill_scanner.skill_scanner_service", mock_scanner),
        ):
            result = await get_skill_security_scan(
                user_context=user_context,
                skill_path="test-skill",
            )

        assert result["is_safe"] is True

    @pytest.mark.asyncio
    async def test_returns_no_results_message_when_none(self):
        """Returns message when no scan results exist."""
        from registry.api.skill_routes import get_skill_security_scan

        mock_skill = _make_mock_skill()
        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=mock_skill)

        mock_scanner = MagicMock()
        mock_scanner.get_scan_result = AsyncMock(return_value=None)

        user_context = {"is_admin": True, "username": "admin", "groups": []}

        with (
            patch("registry.api.skill_routes.get_skill_service", return_value=mock_service),
            patch("registry.services.skill_scanner.skill_scanner_service", mock_scanner),
        ):
            result = await get_skill_security_scan(
                user_context=user_context,
                skill_path="test-skill",
            )

        assert "No security scan results available" in result["message"]

    @pytest.mark.asyncio
    async def test_returns_404_for_nonexistent_skill(self):
        """Returns 404 when skill does not exist."""
        from fastapi import HTTPException

        from registry.api.skill_routes import get_skill_security_scan

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=None)

        user_context = {"is_admin": True, "username": "admin", "groups": []}

        with patch("registry.api.skill_routes.get_skill_service", return_value=mock_service):
            with pytest.raises(HTTPException) as exc_info:
                await get_skill_security_scan(
                    user_context=user_context,
                    skill_path="nonexistent",
                )

        assert exc_info.value.status_code == 404


class TestRescanSkill:
    """Tests for POST /api/skills/{path}/rescan."""

    @pytest.mark.asyncio
    async def test_non_admin_returns_403(self):
        """Non-admin user gets 403 on rescan."""
        from fastapi import HTTPException

        from registry.api.skill_routes import rescan_skill

        user_context = {"is_admin": False, "username": "user", "groups": []}
        mock_request = MagicMock()

        with pytest.raises(HTTPException) as exc_info:
            await rescan_skill(
                http_request=mock_request,
                user_context=user_context,
                skill_path="test-skill",
            )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_returns_404_for_nonexistent_skill(self):
        """Returns 404 when skill does not exist."""
        from fastapi import HTTPException

        from registry.api.skill_routes import rescan_skill

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=None)

        user_context = {"is_admin": True, "username": "admin", "groups": []}
        mock_request = MagicMock()

        with patch("registry.api.skill_routes.get_skill_service", return_value=mock_service):
            with pytest.raises(HTTPException) as exc_info:
                await rescan_skill(
                    http_request=mock_request,
                    user_context=user_context,
                    skill_path="nonexistent",
                )

        assert exc_info.value.status_code == 404


class TestScanUsesSkillCredentials:
    """Both scan paths must fetch SKILL.md with the same auth as the health check."""

    GITHUB_HEADERS = {"Authorization": "Bearer ghs_installation_token"}

    @staticmethod
    def _skill(auth_scheme, encrypted=None):
        skill = _make_mock_skill(
            skill_md_url="https://raw.githubusercontent.com/org/repo/main/SKILL.md"
        )
        skill.auth_scheme = auth_scheme
        skill.auth_credential_encrypted = encrypted
        skill.auth_header_name = None
        return skill

    @staticmethod
    def _scanner():
        config = MagicMock()
        config.enabled = True
        config.scan_on_registration = True
        scanner = MagicMock()
        scanner.get_scan_config.return_value = config
        scanner.scan_skill = AsyncMock(return_value=_make_safe_scan_result("/test-skill"))
        scanner.get_scan_result = AsyncMock(return_value=None)
        return scanner

    async def _registration_scan(self, skill):
        from registry.api.skill_routes import _perform_skill_security_scan_on_registration

        scanner = self._scanner()
        get_auth_headers = AsyncMock(return_value=self.GITHUB_HEADERS)
        with (
            patch("registry.services.skill_scanner.skill_scanner_service", scanner),
            patch(
                "registry.services.skill_service._github_auth.get_auth_headers",
                get_auth_headers,
            ),
            patch(
                "registry.utils.credential_encryption.decrypt_credential",
                return_value="skill-token",
            ),
        ):
            await _perform_skill_security_scan_on_registration(skill, AsyncMock())
        return scanner.scan_skill.call_args.kwargs, get_auth_headers

    async def _rescan(self, skill):
        from registry.api.skill_routes import rescan_skill

        scanner = self._scanner()
        service = AsyncMock()
        service.get_skill = AsyncMock(return_value=skill)
        get_auth_headers = AsyncMock(return_value=self.GITHUB_HEADERS)
        with (
            patch("registry.api.skill_routes.get_skill_service", return_value=service),
            patch("registry.services.skill_scanner.skill_scanner_service", scanner),
            patch(
                "registry.services.skill_service._github_auth.get_auth_headers",
                get_auth_headers,
            ),
            patch(
                "registry.utils.credential_encryption.decrypt_credential",
                return_value="skill-token",
            ),
        ):
            await rescan_skill(
                http_request=MagicMock(),
                user_context={"is_admin": True, "username": "admin", "groups": []},
                skill_path="test-skill",
            )
        return scanner.scan_skill.call_args.kwargs, get_auth_headers

    @pytest.mark.asyncio
    async def test_registration_scan_uses_global_credentials(self):
        kwargs, get_auth_headers = await self._registration_scan(self._skill("global_credentials"))

        assert kwargs["headers"] == self.GITHUB_HEADERS
        assert get_auth_headers.call_args.kwargs == {"allow_global_credentials": True}

    @pytest.mark.asyncio
    async def test_rescan_uses_global_credentials(self):
        kwargs, get_auth_headers = await self._rescan(self._skill("global_credentials"))

        assert kwargs["headers"] == self.GITHUB_HEADERS
        assert get_auth_headers.call_args.kwargs == {"allow_global_credentials": True}

    @pytest.mark.asyncio
    async def test_rescan_uses_skill_bearer_credential(self):
        kwargs, get_auth_headers = await self._rescan(self._skill("bearer", "encrypted"))

        assert kwargs["headers"] == {"Authorization": "Bearer skill-token"}
        get_auth_headers.assert_not_called()

    @pytest.mark.asyncio
    async def test_registration_scan_uses_skill_bearer_credential(self):
        kwargs, get_auth_headers = await self._registration_scan(self._skill("bearer", "encrypted"))

        assert kwargs["headers"] == {"Authorization": "Bearer skill-token"}
        get_auth_headers.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scan", ["_registration_scan", "_rescan"])
    async def test_public_skill_scanned_without_headers(self, scan):
        kwargs, get_auth_headers = await getattr(self, scan)(self._skill("none"))

        assert kwargs.get("headers") is None
        get_auth_headers.assert_not_called()


class TestRegistrationWithScanning:
    """Tests for scan-on-registration behavior."""

    @pytest.mark.asyncio
    async def test_scanning_skipped_when_disabled(self):
        """Security scan is skipped when scan_on_registration is disabled."""
        from registry.api.skill_routes import _perform_skill_security_scan_on_registration

        mock_skill = _make_mock_skill()
        mock_service = AsyncMock()

        mock_config = MagicMock()
        mock_config.enabled = True
        mock_config.scan_on_registration = False

        mock_scanner = MagicMock()
        mock_scanner.get_scan_config.return_value = mock_config
        mock_scanner.scan_skill = AsyncMock()

        with patch(
            "registry.services.skill_scanner.skill_scanner_service",
            mock_scanner,
        ):
            await _perform_skill_security_scan_on_registration(mock_skill, mock_service)

        mock_scanner.scan_skill.assert_not_called()

    @pytest.mark.asyncio
    async def test_safe_skill_not_disabled(self):
        """Safe skill is not disabled after scan."""
        from registry.api.skill_routes import _perform_skill_security_scan_on_registration

        mock_skill = _make_mock_skill()
        mock_service = AsyncMock()
        mock_service.toggle_skill = AsyncMock()

        safe_result = _make_safe_scan_result("/test-skill")

        mock_config = MagicMock()
        mock_config.enabled = True
        mock_config.scan_on_registration = True
        mock_config.block_unsafe_skills = True
        mock_config.add_security_pending_tag = True

        mock_scanner = MagicMock()
        mock_scanner.get_scan_config.return_value = mock_config
        mock_scanner.scan_skill = AsyncMock(return_value=safe_result)

        with patch(
            "registry.services.skill_scanner.skill_scanner_service",
            mock_scanner,
        ):
            await _perform_skill_security_scan_on_registration(mock_skill, mock_service)

        mock_service.toggle_skill.assert_not_called()


class TestUserCanModifySkill:
    """Dual-gate authorization for skill mutation (scope AND owner/admin).

    The caller must hold the canonical per-resource skill-mutation scope
    (modify/delete/toggle_skill for the skill name, or "all") AND be admin or
    owner. Previously this was owner-or-admin only, which left the seeded
    skill-mutation scopes inert. The scope half matches every other family; the
    always-required-scope ownership half follows the stricter server/custom-entity
    model (see _user_can_modify_skill for why this is stricter than agents).
    """

    def _skill(self, owner="alice", name="test-skill"):
        skill = MagicMock()
        skill.name = name
        skill.owner = owner
        # A legacy skill: no owner id, not a peer or catalog copy.
        skill.owner_id = None
        skill.registered_by = None
        skill.sync_metadata = None
        skill.source = None
        return skill

    def test_admin_bypasses_both_checks(self):
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {"is_admin": True, "username": "admin", "ui_permissions": {}}
        assert _user_can_modify_skill(self._skill(), ctx) is True

    def test_owner_with_scope_allowed(self):
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {
            "is_admin": False,
            "username": "alice",
            "ui_permissions": {"modify_skill": ["all"]},
        }
        assert _user_can_modify_skill(self._skill(owner="alice"), ctx) is True

    def test_owner_without_scope_denied(self):
        # The key regression this fixes: ownership alone is no longer enough.
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {"is_admin": False, "username": "alice", "ui_permissions": {}}
        assert _user_can_modify_skill(self._skill(owner="alice"), ctx) is False

    def test_scope_without_ownership_denied(self):
        # Holding the scope but not owning the skill (and not admin) is denied:
        # the ownership half of the dual gate still applies to non-admins.
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {
            "is_admin": False,
            "username": "bob",
            "ui_permissions": {"modify_skill": ["all"]},
        }
        assert _user_can_modify_skill(self._skill(owner="alice"), ctx) is False

    def test_per_action_scope_resolution(self):
        # Each action resolves to its own scope; a modify grant does not satisfy
        # a delete/toggle check.
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {
            "is_admin": False,
            "username": "alice",
            "ui_permissions": {"modify_skill": ["all"]},
        }
        skill = self._skill(owner="alice")
        assert _user_can_modify_skill(skill, ctx, action="modify") is True
        assert _user_can_modify_skill(skill, ctx, action="delete") is False
        assert _user_can_modify_skill(skill, ctx, action="toggle") is False

    def test_per_resource_scope_grant(self):
        # A grant scoped to the specific skill name (not "all") also satisfies
        # the scope half.
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {
            "is_admin": False,
            "username": "alice",
            "ui_permissions": {"delete_skill": ["test-skill"]},
        }
        assert _user_can_modify_skill(self._skill(owner="alice"), ctx, action="delete") is True

    def test_owner_and_username_both_none_still_denied_without_scope(self):
        # Defensive: owner == username is trivially True when both are None, but
        # the scope half fails closed first, so a scopeless caller is still denied.
        from registry.api.skill_routes import _user_can_modify_skill

        ctx = {"is_admin": False, "username": None, "ui_permissions": {}}
        assert _user_can_modify_skill(self._skill(owner=None), ctx) is False


class TestSkillMutationEndpointsWireCorrectAction:
    """Regression guard: each mutation endpoint must resolve to ITS OWN scope.

    The endpoints call ``_user_can_modify_skill(existing, ctx, action=...)``. A
    regression that dropped the action (defaulting delete/toggle back to
    "modify") would pass every direct-call test above, so these exercise the
    endpoints end-to-end: a non-admin owner holding ONLY ``modify_skill`` must be
    denied on delete and toggle (the modify grant must not satisfy them). This is
    the same cross-action bleed that previously bit agent toggle/modify.
    """

    def _skill(self, owner="alice", name="test-skill"):
        skill = MagicMock()
        skill.name = name
        skill.owner = owner
        skill.path = "/test-skill"
        # A legacy skill: no owner id, not a peer or catalog copy.
        skill.owner_id = None
        skill.registered_by = None
        skill.sync_metadata = None
        skill.source = None
        # Readable by the caller, so a denial is the 403 for the action itself
        # rather than the not-found answer for a skill they cannot see.
        skill.visibility = "public"
        return skill

    def _owner_ctx_with_modify_only(self):
        return {
            "is_admin": False,
            "username": "alice",
            "ui_permissions": {"modify_skill": ["all"], "list_skills": ["all"]},
        }

    @pytest.mark.asyncio
    async def test_delete_denied_with_modify_only_grant(self):
        from fastapi import HTTPException

        from registry.api.skill_routes import delete_skill

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=self._skill())
        mock_request = MagicMock()

        with patch("registry.api.skill_routes.get_skill_service", return_value=mock_service):
            with pytest.raises(HTTPException) as exc_info:
                await delete_skill(
                    http_request=mock_request,
                    user_context=self._owner_ctx_with_modify_only(),
                    skill_path="test-skill",
                )

        assert exc_info.value.status_code == 403
        mock_service.delete_skill.assert_not_called()

    @pytest.mark.asyncio
    async def test_toggle_denied_with_modify_only_grant(self):
        from fastapi import HTTPException

        from registry.api.skill_routes import ToggleStateRequest, toggle_skill

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=self._skill())
        mock_request = MagicMock()

        with patch("registry.api.skill_routes.get_skill_service", return_value=mock_service):
            with pytest.raises(HTTPException) as exc_info:
                await toggle_skill(
                    http_request=mock_request,
                    request=ToggleStateRequest(enabled=False),
                    user_context=self._owner_ctx_with_modify_only(),
                    skill_path="test-skill",
                )

        assert exc_info.value.status_code == 403
        mock_service.toggle_skill.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_allowed_with_delete_grant(self):
        # Positive control: the matching grant lets the owner through.
        from registry.api.skill_routes import delete_skill

        mock_service = AsyncMock()
        mock_service.get_skill = AsyncMock(return_value=self._skill())
        mock_service.delete_skill = AsyncMock(return_value=True)
        mock_request = MagicMock()

        ctx = {
            "is_admin": False,
            "username": "alice",
            "ui_permissions": {"delete_skill": ["all"]},
        }

        with (
            patch("registry.api.skill_routes.get_skill_service", return_value=mock_service),
            patch("registry.api.skill_routes.send_registration_webhook", new=AsyncMock()),
        ):
            await delete_skill(
                http_request=mock_request,
                user_context=ctx,
                skill_path="test-skill",
            )

        mock_service.delete_skill.assert_awaited_once()


class TestSkillManagementNotAdminConferring:
    """Finding #4: skill-management scopes must not confer registry admin.

    An admin granting a non-admin skill-manager group the seeded skill scope set
    (publish/modify/delete/toggle_skill: ["all"]) must NOT silently promote that
    group to full registry admin.
    """

    def test_skill_mutation_scopes_excluded(self):
        from registry.auth.privileged_constants import is_admin_conferring_action

        assert is_admin_conferring_action("publish_skill") is False
        assert is_admin_conferring_action("modify_skill") is False
        assert is_admin_conferring_action("delete_skill") is False
        assert is_admin_conferring_action("toggle_skill") is False

    def test_list_skills_still_non_conferring(self):
        from registry.auth.privileged_constants import is_admin_conferring_action

        assert is_admin_conferring_action("list_skills") is False

    def test_real_admin_actions_still_confer(self):
        # The exclusion must be surgical: genuine management scopes still confer.
        from registry.auth.privileged_constants import is_admin_conferring_action

        assert is_admin_conferring_action("register_service") is True
        assert is_admin_conferring_action("modify_agent") is True
        assert is_admin_conferring_action("delete_service") is True

    def test_user_is_admin_deriver_honors_exclusion(self):
        # The per-request admin check must honor the exclusion, not just the
        # predicate in isolation: a skill-manager grant does not promote to admin.
        from registry.auth.dependencies import _user_is_admin

        assert _user_is_admin({"modify_skill": ["all"]}) is False
        assert _user_is_admin({"publish_skill": ["all"]}) is False
        assert (
            _user_is_admin(
                {
                    "publish_skill": ["all"],
                    "modify_skill": ["all"],
                    "delete_skill": ["all"],
                    "toggle_skill": ["all"],
                    "list_skills": ["all"],
                }
            )
            is False
        )

    def test_user_is_admin_still_true_for_genuine_admin_scope(self):
        # A context that ALSO holds a genuine admin scope must still be admin: the
        # skill exclusion must not poison an otherwise-admin grant set.
        from registry.auth.dependencies import _user_is_admin

        assert _user_is_admin({"modify_skill": ["all"], "register_service": ["all"]}) is True

    def test_repo_write_guard_deriver_honors_exclusion(self):
        # The privileged-write guard (repo layer) defers to the same predicate, so
        # skill scopes are not admin-conferring there either.
        from registry.repositories.documentdb.scope_repository import _grants_admin

        assert _grants_admin({"publish_skill": ["all"]}) is False
        assert _grants_admin({"modify_skill": ["all"]}) is False
        assert _grants_admin({"register_service": ["all"]}) is True


# ---------------------------------------------------------------------------
# A scan that could not complete is not an unsafe verdict.
#
# scan_skill() reports is_safe=False with zero findings when it raises, so
# branching on is_safe alone disabled skills the scanner never assessed — a
# skill whose SKILL.md merely failed to download, for instance.
# ---------------------------------------------------------------------------


def _make_failed_scan_result(skill_path):
    """Create a scan result for a scan that raised rather than reached a verdict."""
    return SkillSecurityScanResult(
        skill_path=skill_path,
        scan_timestamp="2026-02-16T10:00:00Z",
        is_safe=False,
        critical_issues=0,
        high_severity=0,
        analyzers_used=["static"],
        raw_output={"error": "boom", "scan_failed": True},
        scan_failed=True,
        error_message="security scan failed (RuntimeError)",
    )


class TestScanFailureDoesNotDisableSkill:
    """block_unsafe_skills must act on verdicts, not on scanner errors."""

    @staticmethod
    def _config(*, block_unsafe=True, block_on_failure=False, add_tag=True):
        config = MagicMock()
        config.enabled = True
        config.scan_on_registration = True
        config.block_unsafe_skills = block_unsafe
        config.add_security_pending_tag = add_tag
        config.block_on_scan_failure = block_on_failure
        return config

    async def _run(self, scan_result, config):
        from registry.api.skill_routes import _perform_skill_security_scan_on_registration

        mock_skill = _make_mock_skill(path=scan_result.skill_path)
        mock_service = AsyncMock()
        mock_service.toggle_skill = AsyncMock()
        mock_service.update_skill = AsyncMock()

        mock_scanner = MagicMock()
        mock_scanner.get_scan_config.return_value = config
        mock_scanner.scan_skill = AsyncMock(return_value=scan_result)

        with patch(
            "registry.services.skill_scanner.skill_scanner_service",
            mock_scanner,
        ):
            await _perform_skill_security_scan_on_registration(mock_skill, mock_service)

        return mock_service

    @pytest.mark.asyncio
    async def test_failed_scan_leaves_skill_enabled(self):
        """A scan that raised must not disable the skill."""
        service = await self._run(_make_failed_scan_result("/test-skill"), self._config())

        service.toggle_skill.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_scan_still_tags_security_pending(self):
        """The warning must stay visible even though the skill stays enabled."""
        service = await self._run(_make_failed_scan_result("/test-skill"), self._config())

        service.update_skill.assert_called_once()
        assert "security-pending" in service.update_skill.call_args[0][1]["tags"]

    @pytest.mark.asyncio
    async def test_real_finding_still_disables_skill(self):
        """Regression guard: an actual finding must still block."""
        service = await self._run(_make_unsafe_scan_result("/test-skill"), self._config())

        service.toggle_skill.assert_called_once_with("/test-skill", enabled=False)

    @pytest.mark.asyncio
    async def test_block_on_scan_failure_restores_fail_closed(self):
        """Operators who want strict fail-closed registration can opt back in."""
        service = await self._run(
            _make_failed_scan_result("/test-skill"),
            self._config(block_on_failure=True),
        )

        service.toggle_skill.assert_called_once_with("/test-skill", enabled=False)

    @pytest.mark.asyncio
    async def test_unsafe_skill_tagged_even_when_blocking_is_off(self):
        """With blocking off, an unsafe skill must still be labelled.

        The tag used to be nested inside the block_unsafe_skills branch, so
        turning blocking off left an unsafe skill both enabled and unlabelled —
        unlike the server and agent paths, which tag independently.
        """
        service = await self._run(
            _make_unsafe_scan_result("/test-skill"),
            self._config(block_unsafe=False),
        )

        service.toggle_skill.assert_not_called()
        service.update_skill.assert_called_once()
        assert "security-pending" in service.update_skill.call_args[0][1]["tags"]


UPDATE_OLD = "https://example.com/old/SKILL.md"
UPDATE_NEW = "https://example.com/new/SKILL.md"
UPDATE_OWNER = {"username": "owner", "is_admin": False, "ui_permissions": {"modify_skill": ["all"]}}
UPDATE_ADMIN = {"username": "admin", "is_admin": True}


@pytest.fixture
def source_update_service():
    digest = hashlib.sha256(b"fixture").hexdigest()
    initial = SkillCard(
        id="stable-id",
        path="/skills/demo",
        name="demo",
        description="Demo",
        owner="owner",
        skill_md_url=UPDATE_OLD,
        auth_scheme="none",
        content_integrity=ContentIntegrity(
            composite_hash=digest,
            file_hashes=[FileHash(path="SKILL.md", sha256=digest, size_bytes=7)],
        ),
    )

    service = skill_service.SkillService()
    service._repo = AsyncMock()
    service._repo.get.return_value = initial
    service._repo.update.side_effect = lambda path, updates: initial.model_copy(update=updates)
    service._search_repo = AsyncMock()
    integrity = AsyncMock(return_value=initial.content_integrity)
    with (
        patch.object(skill_routes, "get_skill_service", return_value=service),
        patch.object(
            skill_routes,
            "check_registration_gate",
            AsyncMock(return_value=SimpleNamespace(allowed=True)),
        ),
        patch.object(skill_service, "_is_safe_url", return_value=True),
        patch.object(skill_service, "_discover_skill_resources", AsyncMock(return_value=None)),
        patch.object(skill_service, "_compute_content_integrity", integrity),
    ):
        yield service, integrity


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [UPDATE_OLD, UPDATE_NEW])
async def test_source_update_fetches_with_existing_credentials(source_update_service, url):
    service, integrity = source_update_service
    initial = service._repo.get.return_value
    initial.auth_scheme = "bearer"
    initial.auth_credential_encrypted = encrypt_credential("fixture-token")
    initial.auth_header_name = "X-Fixture"
    request = SkillRegistrationRequest(name="demo", description="Demo", skill_md_url=url)
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    result = await skill_routes.update_skill(http, request, UPDATE_OWNER, "demo")

    if url == UPDATE_NEW:
        assert integrity.await_args.args[2:5] == ("bearer", "fixture-token", "X-Fixture")
        assert str(result.skill_md_raw_url) == url
    else:
        integrity.assert_not_awaited()
    assert str(result.skill_md_url) == url
    assert service._repo.get.await_count == 1


@pytest.mark.asyncio
async def test_source_update_returns_generic_error(source_update_service):
    service, integrity = source_update_service
    integrity.side_effect = SkillUrlValidationError(UPDATE_NEW, "private transport detail")
    request = SkillRegistrationRequest(name="demo", description="Demo", skill_md_url=UPDATE_NEW)
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    with pytest.raises(HTTPException) as error:
        await skill_routes.update_skill(http, request, UPDATE_OWNER, "demo")
    assert error.value.status_code == 400
    assert error.value.detail == "Could not update skill source"
    service._repo.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_source_update_accepts_new_credentials(source_update_service):
    _, integrity = source_update_service
    request = SkillRegistrationRequest(
        name="demo",
        description="Demo",
        skill_md_url=UPDATE_NEW,
        auth_scheme="bearer",
        auth_credential="new-fixture-token",
    )
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    await skill_routes.update_skill(http, request, UPDATE_OWNER, "demo")
    assert integrity.await_args.args[2:4] == ("bearer", "new-fixture-token")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scheme,context,url,requested,status",
    [
        ("none", UPDATE_OWNER, UPDATE_NEW, "global_credentials", 403),
        ("global_credentials", UPDATE_OWNER, UPDATE_NEW, None, 403),
        ("global_credentials", UPDATE_OWNER, UPDATE_NEW, "none", 200),
        ("global_credentials", UPDATE_ADMIN, UPDATE_NEW, None, 200),
        ("none", UPDATE_ADMIN, UPDATE_NEW, "global_credentials", 200),
    ],
)
async def test_existing_source_update_permissions(
    source_update_service, scheme, context, url, requested, status
):
    service, integrity = source_update_service
    service._repo.get.return_value.auth_scheme = scheme
    fields = {"name": "demo", "description": "Demo", "skill_md_url": url}
    if requested is not None:
        fields["auth_scheme"] = requested
    request = SkillRegistrationRequest(**fields)
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    try:
        await skill_routes.update_skill(http, request, context, "demo")
        actual = 200
    except HTTPException as error:
        actual = error.status_code
    assert actual == status
    if status == 403:
        integrity.assert_not_awaited()
        service._repo.update.assert_not_awaited()
    else:
        assert integrity.await_args.args[2] == (requested or scheme)
        service._repo.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_refuses_a_rename(source_update_service):
    service, _ = source_update_service
    request = SkillRegistrationRequest(name="other", description="Demo", skill_md_url=UPDATE_OLD)
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    with pytest.raises(HTTPException) as error:
        await skill_routes.update_skill(http, request, UPDATE_OWNER, "demo")
    assert error.value.status_code == 400
    assert "cannot be renamed" in error.value.detail
    service._repo.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "detail"),
    [
        (SkillAlreadyExistsError("demo"), "Skill 'demo' already exists"),
        (
            AssetIdConflictError(asset_type="skill", asset_id="x"),
            "Skill with id 'x' already exists",
        ),
    ],
)
async def test_update_maps_a_collision_to_409(source_update_service, raised, detail):
    service, _ = source_update_service
    service._repo.update.side_effect = raised
    request = SkillRegistrationRequest(name="demo", description="Demo", skill_md_url=UPDATE_OLD)
    http = Request({"type": "http", "method": "PUT", "path": "/api/skills/demo", "headers": []})
    with pytest.raises(HTTPException) as error:
        await skill_routes.update_skill(http, request, UPDATE_OWNER, "demo")
    assert (error.value.status_code, error.value.detail) == (409, detail)
