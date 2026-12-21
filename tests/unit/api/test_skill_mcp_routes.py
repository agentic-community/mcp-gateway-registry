"""Route tests for the MCP Skills extension endpoints (issue #1989).

Covers GET /api/skills/mcp-manifests, GET /api/skills/{path}/mcp-status,
the encoding=base64 option and the inline-resource fix on /content, and that
skill read routes never return the stored MCP frontmatter.
"""

import base64
from typing import Any
from unittest.mock import (
    AsyncMock,
    MagicMock,
    patch,
)

import httpx
import pytest
from fastapi.testclient import TestClient

from registry.exceptions import SkillValidationError
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillMcpManifestList,
    SkillMcpStatus,
    SkillResource,
    SkillResourceManifest,
)

SKILL_PATH: str = "/skills/pdf-tools"
NON_UTF8_BYTES: bytes = b"---\nname: pdf-tools\n---\n\xff\xfe binary tail"


def _card(
    skill_md_content: str | None = None,
    visibility: str = "public",
) -> SkillCard:
    return SkillCard(
        path=SKILL_PATH,
        name="pdf-tools",
        description="Fill PDF forms.",
        skill_md_url="https://example.com/SKILL.md",
        skill_md_raw_url="https://raw.example.com/SKILL.md",
        skill_md_content=skill_md_content,
        visibility=visibility,
        owner="alice",
        resource_manifest=SkillResourceManifest(
            scripts=[SkillResource(path="scripts/extract.py", type="script")]
        ),
        content_integrity=ContentIntegrity(
            composite_hash="c" * 64,
            file_hashes=[FileHash(path="SKILL.md", sha256="a" * 64, size_bytes=3)],
            skill_md_frontmatter={"name": "pdf-tools", "description": "secret-frontmatter"},
            skill_md_frontmatter_problem=None,
        ),
    )


def _user(
    **overrides: Any,
) -> dict[str, Any]:
    user = {
        "username": "carol",
        "is_admin": False,
        "groups": [],
        "scopes": [],
        "ui_permissions": {"list_skills": ["all"]},
        "accessible_skills": ["all"],
        "auth_method": "session",
    }
    user.update(overrides)
    return user


@pytest.fixture
def service() -> MagicMock:
    svc = MagicMock()
    svc.get_skill = AsyncMock(return_value=_card())
    svc.list_mcp_manifests_for_user = AsyncMock(return_value=SkillMcpManifestList())
    svc.get_mcp_status = AsyncMock(return_value=SkillMcpStatus(path=SKILL_PATH, served=True))
    svc.record_skill_health = AsyncMock()
    return svc


def _client(
    service: MagicMock,
    user: dict[str, Any],
):
    from registry.auth.dependencies import nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user
    with (
        patch("registry.api.skill_routes.get_skill_service", return_value=service),
        patch("registry.health.service.health_service", MagicMock()),
        patch("registry.core.nginx_service.nginx_service", MagicMock()),
    ):
        yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def client(mock_settings, service):
    yield from _client(service, _user())


@pytest.fixture
def view_all_client(mock_settings, service):
    yield from _client(
        service,
        _user(ui_permissions={"list_skills": ["all"], "view_all": ["all"]}),
    )


@pytest.mark.unit
class TestManifestsRoute:
    def test_not_read_as_a_skill_path(self, client, service):
        response = client.get("/api/skills/mcp-manifests")
        assert response.status_code == 200
        assert response.json() == {"skills": [], "skipped_count": 0}
        service.get_skill.assert_not_awaited()

    def test_storage_failure_is_503(self, client, service):
        service.list_mcp_manifests_for_user = AsyncMock(side_effect=RuntimeError("db down"))
        response = client.get("/api/skills/mcp-manifests")
        assert response.status_code == 503


@pytest.mark.unit
class TestStatusRoute:
    def test_reports_status_with_detail_for_content_reader(self, client, service):
        response = client.get(f"/api/skills{SKILL_PATH.removeprefix('/skills')}/mcp-status")
        assert response.status_code == 200
        assert service.get_mcp_status.await_args.kwargs["include_detail"] is True

    def test_unreadable_skill_is_404_not_403(self, client, service):
        service.get_skill = AsyncMock(return_value=_card(visibility="private"))
        response = client.get("/api/skills/pdf-tools/mcp-status")
        assert response.status_code == 404

    def test_missing_skill_is_404(self, client, service):
        service.get_skill = AsyncMock(return_value=None)
        assert client.get("/api/skills/pdf-tools/mcp-status").status_code == 404

    def test_view_all_gets_reason_without_detail(self, view_all_client, service):
        service.get_skill = AsyncMock(return_value=_card(visibility="private"))
        response = view_all_client.get("/api/skills/pdf-tools/mcp-status")
        assert response.status_code == 200
        assert service.get_mcp_status.await_args.kwargs["include_detail"] is False


@pytest.mark.unit
class TestContentEncoding:
    @pytest.fixture(autouse=True)
    def _accept_any_bytes(self):
        """These tests pin encodings, not baselines (see test_skill_content_gate.py)."""
        with patch("registry.api.skill_routes.verify_served_bytes", AsyncMock()):
            yield

    def test_skill_md_bytes_exact(self, client):
        upstream = httpx.Response(200, content=NON_UTF8_BYTES)
        with patch(
            "registry.api.skill_routes._fetch_authenticated_content",
            AsyncMock(return_value=upstream),
        ):
            response = client.get("/api/skills/pdf-tools/content", params={"encoding": "base64"})
        body = response.json()
        assert response.status_code == 200
        assert base64.b64decode(body["content_base64"]) == NON_UTF8_BYTES
        assert body["size_bytes"] == len(NON_UTF8_BYTES)
        assert body["path"] == "SKILL.md"

    def test_resource_bytes_exact(self, client):
        upstream = httpx.Response(200, content=b"\xff\x00 script")
        with patch(
            "registry.api.skill_routes._fetch_authenticated_content",
            AsyncMock(return_value=upstream),
        ):
            response = client.get(
                "/api/skills/pdf-tools/content",
                params={"encoding": "base64", "resource": "scripts/extract.py"},
            )
        assert base64.b64decode(response.json()["content_base64"]) == b"\xff\x00 script"

    def test_default_encoding_unchanged(self, client):
        upstream = httpx.Response(200, content=b"# hello")
        with patch(
            "registry.api.skill_routes._fetch_authenticated_content",
            AsyncMock(return_value=upstream),
        ):
            body = client.get("/api/skills/pdf-tools/content").json()
        assert body["content"] == "# hello"
        assert "content_base64" not in body

    def test_inline_skill_bytes(self, client, service):
        service.get_skill = AsyncMock(return_value=_card(skill_md_content="# inline"))
        response = client.get("/api/skills/pdf-tools/content", params={"encoding": "base64"})
        assert base64.b64decode(response.json()["content_base64"]) == b"# inline"

    @pytest.mark.parametrize("encoding", ["text", "base64"])
    def test_inline_skill_has_no_resources(self, client, service, encoding):
        service.get_skill = AsyncMock(return_value=_card(skill_md_content="# inline"))
        response = client.get(
            "/api/skills/pdf-tools/content",
            params={"encoding": encoding, "resource": "scripts/extract.py"},
        )
        assert response.status_code == 404


@pytest.mark.unit
class TestRefreshResourcesRoute:
    def test_over_the_file_limit_is_400_and_writes_nothing(self, client, service):
        from registry.auth.csrf import verify_csrf_token_flexible
        from registry.main import app

        app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
        service.get_skill = AsyncMock(return_value=_card())
        service.update_skill = AsyncMock()
        with (
            patch("registry.api.skill_routes._user_can_modify_skill", return_value=True),
            patch(
                "registry.api.skill_routes._discover_skill_resources",
                AsyncMock(side_effect=SkillValidationError("limit (MCP_MAX_SKILL_FILES) is 512")),
            ),
        ):
            response = client.post("/api/skills/pdf-tools/refresh-resources")
        assert response.status_code == 400
        assert "MCP_MAX_SKILL_FILES" in response.json()["detail"]
        service.update_skill.assert_not_awaited()


@pytest.mark.unit
class TestStoredFrontmatterNeverReturned:
    @pytest.mark.parametrize("fixture_name", ["client", "view_all_client"])
    def test_skill_detail_omits_mcp_fields(self, request, fixture_name):
        test_client = request.getfixturevalue(fixture_name)
        response = test_client.get("/api/skills/pdf-tools")
        assert response.status_code == 200
        integrity = response.json()["content_integrity"]
        assert "skill_md_frontmatter" not in integrity
        assert "skill_md_frontmatter_problem" not in integrity
        assert "secret-frontmatter" not in response.text
        assert integrity["file_hashes"]
