"""Integration tests for skill API endpoints."""

import hashlib
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from registry.exceptions import SkillUrlValidationError
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillResource,
    SkillResourceManifest,
)
from registry.services import skill_service
from registry.utils.credential_encryption import encrypt_credential

OLD_URL = "https://raw.githubusercontent.com/example/skills/old/SKILL.md"
NEW_URL = "https://raw.githubusercontent.com/example/skills/new/SKILL.md"
OLD_CONTENT = b"# Old skill\n"
NEW_CONTENT = b"---\nname: demo\ndescription: Updated skill\n---\n# Updated skill\n"
RESOURCE_CONTENT = b"# Updated reference\n"
RESOURCES = {"references": "reference", "scripts": "script", "agents": "agent", "assets": "asset"}


# Sample skill data for testing
SAMPLE_SKILL_DATA = {
    "name": "test-skill",
    "description": "A test skill for integration testing",
    "skill_md_url": "https://raw.githubusercontent.com/test/skills/main/SKILL.md",
    "tags": ["test", "integration"],
    "visibility": "public",
}


@pytest.fixture
def skill_data():
    """Sample skill data for testing."""
    return SAMPLE_SKILL_DATA.copy()


@pytest.fixture
def mock_url_validation():
    """Mock SKILL.md URL validation to avoid network requests."""
    with patch(
        "registry.services.skill_service._validate_skill_md_url",
        new_callable=AsyncMock,
    ) as mock:
        mock.return_value = {
            "valid": True,
            "content_version": "abc123def456",
            "content_updated_at": None,
        }
        yield mock


@pytest.fixture
def mock_auth_admin():
    """Mock authentication returning admin user context."""
    admin_context = {
        "username": "admin",
        "groups": ["mcp-registry-admin"],
        "scopes": ["mcp-servers-unrestricted/read", "mcp-servers-unrestricted/execute"],
        "is_admin": True,
        "can_modify_servers": True,
    }
    with patch(
        "registry.api.skill_routes.nginx_proxied_auth",
        return_value=admin_context,
    ):
        yield admin_context


@pytest.fixture
def mock_auth_user():
    """Mock authentication returning regular user context."""
    user_context = {
        "username": "testuser",
        "groups": ["mcp-registry-user"],
        "scopes": ["mcp-servers-unrestricted/read"],
        "is_admin": False,
        "can_modify_servers": False,
    }
    with patch(
        "registry.api.skill_routes.nginx_proxied_auth",
        return_value=user_context,
    ):
        yield user_context


@pytest.fixture
def mock_skill_repository():
    """Mock skill repository."""
    mock_repo = AsyncMock()
    mock_repo.ensure_indexes = AsyncMock()
    mock_repo.create = AsyncMock()
    mock_repo.get = AsyncMock(return_value=None)
    mock_repo.find_by_id = AsyncMock(return_value=None)
    mock_repo.list_all = AsyncMock(return_value=[])
    mock_repo.list_filtered = AsyncMock(return_value=[])
    mock_repo.update = AsyncMock()
    mock_repo.delete = AsyncMock(return_value=True)
    mock_repo.set_state = AsyncMock(return_value=True)
    mock_repo.get_state = AsyncMock(return_value=True)
    return mock_repo


@pytest.fixture
def mock_search_repository():
    """Mock search repository."""
    mock_repo = AsyncMock()
    mock_repo.index_skill = AsyncMock()
    mock_repo.remove_entity = AsyncMock()
    return mock_repo


class TestSkillModels:
    """Test skill data model validation."""

    def test_skill_card_creation(self):
        """Test SkillCard model creation."""
        from registry.schemas.skill_models import SkillCard

        skill = SkillCard(
            path="/skills/test-skill",
            name="test-skill",
            description="A test skill",
            skill_md_url="https://test.com/SKILL.md",
        )

        assert skill.path == "/skills/test-skill"
        assert skill.name == "test-skill"
        assert skill.is_enabled is True

    def test_skill_registration_request_validation(self, skill_data):
        """Test SkillRegistrationRequest validation."""
        from registry.schemas.skill_models import SkillRegistrationRequest

        request = SkillRegistrationRequest(**skill_data)
        assert request.name == "test-skill"
        assert "test" in request.tags

    def test_skill_info_from_card(self):
        """Test creating SkillInfo from SkillCard."""
        from registry.schemas.skill_models import SkillCard, SkillInfo

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test skill",
            skill_md_url="https://test.com/SKILL.md",
            tags=["tag1", "tag2"],
        )

        from uuid import uuid4

        info = SkillInfo(
            id=str(uuid4()),
            path=skill.path,
            name=skill.name,
            description=skill.description,
            skill_md_url=str(skill.skill_md_url),
            tags=skill.tags,
            is_enabled=skill.is_enabled,
            visibility=skill.visibility,
        )

        assert info.path == "/skills/test"
        assert len(info.tags) == 2


class TestSkillService:
    """Test skill service functionality."""

    @pytest.fixture
    def service(self, mock_skill_repository, mock_search_repository):
        digest = hashlib.sha256(OLD_CONTENT).hexdigest()
        card = SkillCard(
            id="stable-id",
            name="demo",
            path="/skills/demo",
            description="Skill",
            owner="owner",
            visibility="private",
            allowed_groups=["team"],
            skill_md_url=OLD_URL,
            skill_md_raw_url=OLD_URL,
            skill_md_content=OLD_CONTENT.decode(),
            content_version=digest[:16],
            content_updated_at=datetime(2026, 1, 1, tzinfo=UTC),
            content_integrity=ContentIntegrity(
                composite_hash=digest,
                file_hashes=[FileHash(path="SKILL.md", sha256=digest, size_bytes=len(OLD_CONTENT))],
            ),
            auth_scheme="bearer",
            auth_credential_encrypted=encrypt_credential("fixture-token"),
        )
        result = skill_service.SkillService()
        result._repo = mock_skill_repository
        result._repo.get.return_value = card
        result._repo.update.side_effect = lambda path, updates: SkillCard.model_validate(
            {**result._repo.get.return_value.model_dump(), **updates}
        )
        result._search_repo = mock_search_repository
        return result

    @pytest.fixture
    def manifest(self):
        return SkillResourceManifest(
            **{
                bucket: [SkillResource(path=f"{bucket}/new.md", type=kind)]
                for bucket, kind in RESOURCES.items()
            }
        )

    @pytest.fixture
    def remote(self, manifest, monkeypatch):
        replies = {"requests": []}

        def respond(request):
            replies["requests"].append(request)
            if request.headers.get("Authorization") != "Bearer fixture-token":
                return httpx.Response(404)
            content = NEW_CONTENT if request.url.path.endswith("/SKILL.md") else RESOURCE_CONTENT
            return replies.get(str(request.url), httpx.Response(200, content=content))

        monkeypatch.setattr(skill_service, "_is_safe_url", lambda url: "127.0.0.1" not in str(url))
        monkeypatch.setattr(
            skill_service,
            "guarded_async_client",
            lambda *args, **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        monkeypatch.setattr(
            skill_service, "_discover_skill_resources", AsyncMock(return_value=manifest)
        )
        monkeypatch.setattr(skill_service, "_github_auth", AsyncMock())
        skill_service._github_auth.get_auth_headers.return_value = {
            "Authorization": "Bearer fixture-token"
        }
        return replies

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scheme,url",
        [
            ("bearer", NEW_URL),
            ("global_credentials", "https://github.com/example/skills/blob/new/SKILL.md"),
        ],
    )
    async def test_replacement_refreshes_source_integrity_and_preserves_settings(
        self, service, remote, manifest, scheme, url
    ):
        before = service._repo.get.return_value
        if scheme == "global_credentials":
            before.auth_scheme = scheme
            before.auth_credential_encrypted = None
        raw = NEW_URL.replace("/new/", "/refs/heads/new/") if "github.com/" in url else url
        updated = await service.update_skill("demo", {"skill_md_url": url})
        assert str(updated.skill_md_raw_url) == raw
        assert updated.skill_md_content is None
        assert updated.content_version == hashlib.sha256(NEW_CONTENT).hexdigest()[:16]
        hashes = dict.fromkeys(
            [f"{bucket}/new.md" for bucket in RESOURCES],
            hashlib.sha256(RESOURCE_CONTENT).hexdigest(),
        )
        hashes["SKILL.md"] = hashlib.sha256(NEW_CONTENT).hexdigest()
        assert {f.path: f.sha256 for f in updated.content_integrity.file_hashes} == hashes
        assert updated.resource_manifest == manifest
        assert not updated.content_integrity.drift_detected
        assert updated.content_updated_at == updated.content_integrity.computed_at
        assert updated.content_updated_at > before.content_updated_at
        assert sum(r.url.path.endswith("/SKILL.md") for r in remote["requests"]) == 1
        changed = {
            "skill_md_url",
            "skill_md_raw_url",
            "skill_md_content",
            "content_version",
            "content_integrity",
            "resource_manifest",
            "content_updated_at",
        }
        assert updated.model_dump(exclude=changed) == before.model_dump(exclude=changed)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("legacy", [False, True])
    async def test_unchanged_resolved_source_skips_fetch(self, service, remote, legacy):
        before = service._repo.get.return_value
        if legacy:
            before.skill_md_url = "https://github.com/example/skills/blob/old/SKILL.md"
            before.skill_md_raw_url = None
            url = "https://raw.githubusercontent.com/example/skills/refs/heads/old/SKILL.md"
        else:
            url = OLD_URL
        updated = await service.update_skill("demo", {"skill_md_url": url, "description": "New"})
        assert updated.content_integrity == before.content_integrity
        assert updated.content_updated_at == before.content_updated_at
        assert updated.description == "New"
        assert remote["requests"] == []

    @pytest.mark.asyncio
    async def test_discovery_failure_keeps_main_baseline(self, service, remote, monkeypatch):
        monkeypatch.setattr(
            skill_service, "_discover_skill_resources", AsyncMock(side_effect=ValueError("details"))
        )
        updated = await service.update_skill("demo", {"skill_md_url": NEW_URL})
        assert updated.resource_manifest is None
        assert (
            updated.content_integrity.file_hashes[0].sha256
            == hashlib.sha256(NEW_CONTENT).hexdigest()
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["unsafe_url", "missing_main", "missing_auth", "redirect"])
    async def test_rejected_replacement_does_not_persist(self, service, remote, failure):
        url = NEW_URL
        if failure == "unsafe_url":
            url = "http://127.0.0.1/SKILL.md"
        elif failure == "missing_main":
            remote[NEW_URL] = httpx.Response(404)
        elif failure == "redirect":
            remote[NEW_URL] = httpx.Response(302, headers={"Location": "http://127.0.0.1/SKILL.md"})
        else:
            service._repo.get.return_value.auth_scheme = "global_credentials"
            skill_service._github_auth.get_auth_headers.return_value = {}
        with pytest.raises(SkillUrlValidationError):
            await service.update_skill("demo", {"skill_md_url": url})
        service._repo.update.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_register_skill(
        self,
        skill_data,
        mock_url_validation,
        mock_skill_repository,
        mock_search_repository,
    ):
        """Test skill registration."""
        from registry.schemas.skill_models import SkillCard, SkillRegistrationRequest
        from registry.services.skill_service import SkillService

        # Setup mock
        created_skill = SkillCard(
            path="/skills/test-skill",
            name="test-skill",
            description="A test skill for integration testing",
            skill_md_url="https://raw.githubusercontent.com/test/skills/main/SKILL.md",
            tags=["test", "integration"],
        )
        mock_skill_repository.create.return_value = created_skill

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        request = SkillRegistrationRequest(**skill_data)
        result = await service.register_skill(request, owner="testuser")

        assert result.name == "test-skill"
        assert result.path == "/skills/test-skill"
        mock_skill_repository.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_register_skill_honors_supplied_id(
        self,
        skill_data,
        mock_url_validation,
        mock_skill_repository,
        mock_search_repository,
    ):
        """A caller-supplied id reaches the built SkillCard verbatim (#1276)."""
        from registry.schemas.skill_models import SkillRegistrationRequest
        from registry.services.skill_service import SkillService

        supplied_id = "arn:aws:bedrock:us-east-1:123456789012:skill/my-skill"

        # Echo back whatever card the service builds, so create() doesn't mask it
        mock_skill_repository.create.side_effect = lambda card: card

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        request = SkillRegistrationRequest(**{**skill_data, "id": supplied_id})
        result = await service.register_skill(request, owner="testuser")

        # The card handed to the repository carries the supplied id...
        created_card = mock_skill_repository.create.call_args.args[0]
        assert created_card.id == supplied_id
        # ...and so does what the service returns
        assert result.id == supplied_id

    @pytest.mark.asyncio
    async def test_register_skill_rejects_duplicate_id(
        self,
        skill_data,
        mock_url_validation,
        mock_skill_repository,
        mock_search_repository,
    ):
        """A caller-supplied id colliding with an existing skill raises (#1276)."""
        from registry.exceptions import AssetIdConflictError
        from registry.schemas.skill_models import SkillRegistrationRequest
        from registry.services.skill_service import SkillService

        mock_skill_repository.find_by_id.return_value = {
            "path": "/other",
            "id": "arn:aws:x",
        }

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        request = SkillRegistrationRequest(**{**skill_data, "id": "arn:aws:x"})
        with pytest.raises(AssetIdConflictError):
            await service.register_skill(request, owner="testuser")

        mock_skill_repository.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_skill(self, mock_skill_repository, mock_search_repository):
        """Test getting a skill by path."""
        from registry.schemas.skill_models import SkillCard
        from registry.services.skill_service import SkillService

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test",
            skill_md_url="https://test.com/SKILL.md",
        )
        mock_skill_repository.get.return_value = skill

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        result = await service.get_skill("/skills/test")
        assert result is not None
        assert result.name == "test"

    @pytest.mark.asyncio
    async def test_list_skills(self, mock_skill_repository, mock_search_repository):
        """Test listing skills."""
        from registry.schemas.skill_models import SkillCard
        from registry.services.skill_service import SkillService

        skills = [
            SkillCard(
                path="/skills/skill1",
                name="skill1",
                description="Skill 1",
                skill_md_url="https://test.com/SKILL.md",
            ),
            SkillCard(
                path="/skills/skill2",
                name="skill2",
                description="Skill 2",
                skill_md_url="https://test.com/SKILL.md",
            ),
        ]
        mock_skill_repository.list_filtered.return_value = skills

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        result = await service.list_skills()
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_toggle_skill(self, mock_skill_repository, mock_search_repository):
        """Test toggling skill enabled state."""
        from registry.schemas.skill_models import SkillCard
        from registry.services.skill_service import SkillService

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test",
            skill_md_url="https://test.com/SKILL.md",
            is_enabled=True,
        )
        mock_skill_repository.set_state.return_value = True
        mock_skill_repository.get.return_value = skill

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        result = await service.toggle_skill("/skills/test", False)
        assert result is True
        mock_skill_repository.set_state.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_skill(self, mock_skill_repository, mock_search_repository):
        """Test skill deletion."""
        from registry.services.skill_service import SkillService

        mock_skill_repository.delete.return_value = True
        mock_search_repository.remove_entity.return_value = True

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        result = await service.delete_skill("/skills/test")
        assert result is True
        mock_search_repository.remove_entity.assert_called_once()
        mock_skill_repository.delete.assert_called_once()


class TestSkillVisibility:
    """Test skill visibility filtering."""

    @pytest.mark.asyncio
    async def test_anonymous_sees_no_skills_without_list_scope(
        self,
        mock_skill_repository,
        mock_search_repository,
    ):
        """Anonymous users see NO skills — including public ones.

        Skills now have a list_skills discovery gate (parity with list_service /
        list_agents): a caller with no list_skills grant discovers zero skills
        before the per-record visibility check. Anonymous (user_context=None)
        holds no grant, so even a public skill is hidden. This is the intended
        behavior change; see scripts/backfill-skill-list-scope.py.
        """
        from registry.schemas.skill_models import SkillCard, VisibilityEnum
        from registry.services.skill_service import SkillService

        public_skill = SkillCard(
            path="/skills/public",
            name="public",
            description="Public skill",
            skill_md_url="https://test.com/SKILL.md",
            visibility=VisibilityEnum.PUBLIC,
        )
        mock_skill_repository.list_filtered.return_value = [public_skill]

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        result = await service.list_skills_for_user(user_context=None)
        assert result == []

    @pytest.mark.asyncio
    async def test_private_skill_hidden_from_others(
        self,
        mock_skill_repository,
        mock_search_repository,
    ):
        """Test that private skills are hidden from non-owners."""
        from registry.schemas.skill_models import SkillCard, VisibilityEnum
        from registry.services.skill_service import SkillService

        private_skill = SkillCard(
            path="/skills/private",
            name="private",
            description="Private skill",
            skill_md_url="https://test.com/SKILL.md",
            visibility=VisibilityEnum.PRIVATE,
            owner="other_user",
        )
        mock_skill_repository.list_filtered.return_value = [private_skill]
        mock_skill_repository.get.return_value = private_skill

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        user_context = {"username": "testuser", "groups": [], "is_admin": False}
        result = await service.list_skills_for_user(user_context=user_context)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_admin_sees_all_skills(
        self,
        mock_skill_repository,
        mock_search_repository,
    ):
        """Test that admin users see all skills."""
        from registry.schemas.skill_models import SkillCard, VisibilityEnum
        from registry.services.skill_service import SkillService

        skills = [
            SkillCard(
                path="/skills/public",
                name="public",
                description="Public skill",
                skill_md_url="https://test.com/SKILL.md",
                visibility=VisibilityEnum.PUBLIC,
            ),
            SkillCard(
                path="/skills/private",
                name="private",
                description="Private skill",
                skill_md_url="https://test.com/SKILL.md",
                visibility=VisibilityEnum.PRIVATE,
                owner="other_user",
            ),
        ]
        mock_skill_repository.list_filtered.return_value = skills

        service = SkillService()
        service._repo = mock_skill_repository
        service._search_repo = mock_search_repository

        admin_context = {"username": "admin", "groups": [], "is_admin": True}
        result = await service.list_skills_for_user(user_context=admin_context)
        assert len(result) == 2


class TestToolValidation:
    """Test tool validation service."""

    @pytest.mark.asyncio
    async def test_validate_tools_all_available(self):
        """Test validation when all tools are available."""
        from registry.schemas.skill_models import SkillCard, ToolReference
        from registry.services.tool_validation_service import ToolValidationService

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test",
            skill_md_url="https://test.com/SKILL.md",
            allowed_tools=[
                ToolReference(tool_name="Read"),
                ToolReference(tool_name="Write"),
            ],
        )

        # Mock server repository
        mock_server_repo = AsyncMock()
        mock_server_repo.list_all.return_value = {
            "/filesystem": {
                "server_name": "filesystem",
                "tool_list": [
                    {"name": "Read"},
                    {"name": "Write"},
                ],
            }
        }
        mock_server_repo.get_state.return_value = True

        service = ToolValidationService()
        service._server_repo = mock_server_repo

        result = await service.validate_tools_available(skill, user_context={"is_admin": True})
        assert result.all_available is True
        assert len(result.missing_tools) == 0
        assert len(result.available_tools) == 2

    @pytest.mark.asyncio
    async def test_validate_tools_some_missing(self):
        """Test validation when some tools are missing."""
        from registry.schemas.skill_models import SkillCard, ToolReference
        from registry.services.tool_validation_service import ToolValidationService

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test",
            skill_md_url="https://test.com/SKILL.md",
            allowed_tools=[
                ToolReference(tool_name="Read"),
                ToolReference(tool_name="NonExistent"),
            ],
        )

        # Mock server repository
        mock_server_repo = AsyncMock()
        mock_server_repo.list_all.return_value = {
            "/filesystem": {
                "server_name": "filesystem",
                "tool_list": [
                    {"name": "Read"},
                ],
            }
        }
        mock_server_repo.get_state.return_value = True

        service = ToolValidationService()
        service._server_repo = mock_server_repo

        result = await service.validate_tools_available(skill, user_context={"is_admin": True})
        assert result.all_available is False
        assert "NonExistent" in result.missing_tools
        assert "Read" in result.available_tools

    @pytest.mark.asyncio
    async def test_validate_no_tools_required(self):
        """Test validation when skill has no required tools."""
        from registry.schemas.skill_models import SkillCard
        from registry.services.tool_validation_service import ToolValidationService

        skill = SkillCard(
            path="/skills/test",
            name="test",
            description="Test",
            skill_md_url="https://test.com/SKILL.md",
            allowed_tools=[],
        )

        service = ToolValidationService()

        result = await service.validate_tools_available(skill, user_context={"is_admin": True})
        assert result.all_available is True
        assert len(result.missing_tools) == 0
        assert len(result.available_tools) == 0


class TestPathUtils:
    """Test path utility functions."""

    def test_normalize_skill_path_basic(self):
        """Test basic path normalization."""
        from registry.utils.path_utils import normalize_skill_path

        assert normalize_skill_path("test") == "/skills/test"
        assert normalize_skill_path("/test") == "/skills/test"
        assert normalize_skill_path("/skills/test") == "/skills/test"

    def test_normalize_skill_path_duplicate_slashes(self):
        """Test path normalization removes duplicate slashes."""
        from registry.utils.path_utils import normalize_skill_path

        assert normalize_skill_path("//test") == "/skills/test"
        assert normalize_skill_path("/skills//test") == "/skills/test"

    def test_extract_skill_name(self):
        """Test extracting skill name from path."""
        from registry.utils.path_utils import extract_skill_name

        assert extract_skill_name("/skills/test") == "test"
        assert extract_skill_name("test") == "test"

    def test_validate_skill_name(self):
        """Test skill name validation."""
        from registry.utils.path_utils import validate_skill_name

        assert validate_skill_name("test") is True
        assert validate_skill_name("test-skill") is True
        assert validate_skill_name("test-skill-v2") is True
        assert validate_skill_name("a1") is True

        assert validate_skill_name("TEST") is False
        assert validate_skill_name("test--skill") is False
        assert validate_skill_name("-test") is False
        assert validate_skill_name("test-") is False
        assert validate_skill_name("test_skill") is False


class TestSkillMetadataProjection:
    """Integration tests for metadata_fields validation on skill endpoints (Issue #1277).

    Full projection logic is tested by 76 unit tests in
    tests/unit/utils/test_metadata_projection.py. These tests verify that the
    endpoint wiring rejects invalid input before reaching the service layer.
    """

    @pytest.fixture
    def skill_test_client(self):
        """TestClient with admin auth overrides for skills."""
        from fastapi.testclient import TestClient

        from registry.auth.dependencies import nginx_proxied_auth
        from registry.main import app

        admin_context = {
            "username": "admin",
            "groups": ["mcp-registry-admin"],
            "scopes": ["mcp-servers-unrestricted/read"],
            "is_admin": True,
            "accessible_services": ["all"],
            "ui_permissions": {"list_service": ["all"]},
            "auth_method": "session",
        }

        app.dependency_overrides[nginx_proxied_auth] = lambda: admin_context
        client = TestClient(app)
        yield client
        app.dependency_overrides.clear()

    @pytest.mark.parametrize(
        "invalid_input,expected_fragment",
        [
            ("$inject", "must not start with '$'"),
            ("a.b.c.d.e.f", "too deep"),
            ("extra..team", "empty parts"),
        ],
        ids=["dollar-prefix", "too-deep", "empty-segment"],
    )
    def test_invalid_metadata_fields_returns_422(
        self, skill_test_client, invalid_input, expected_fragment
    ):
        """Invalid metadata_fields values return 422 with a descriptive error."""
        response = skill_test_client.get(f"/api/skills?metadata_fields={invalid_input}")
        assert response.status_code == 422
        assert expected_fragment in response.json()["detail"].lower()
