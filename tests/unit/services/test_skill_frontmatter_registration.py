"""Frontmatter validation and ``version`` fill on skill register and update."""

from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from registry.exceptions import SkillValidationError
from registry.schemas.skill_models import (
    MAX_SKILL_TOOLS,
    ContentIntegrity,
    SkillCard,
    SkillRegistrationRequest,
    ToolReference,
)
from registry.services.skill_frontmatter import read_registration_frontmatter
from registry.services.skill_service import (
    SkillService,
    _apply_frontmatter_version,
    _check_skill_md_frontmatter,
    _fill_update_version,
    _listed_registry_tools,
    _validate_skill_md_frontmatter,
)
from registry.utils.url_utils import skill_md_folder_name

_RAW_URL = "https://raw.githubusercontent.com/acme/skills/refs/heads/main/skills/pdf/SKILL.md"
_ROOT_URL = "https://raw.githubusercontent.com/acme/skills/refs/heads/main/SKILL.md"


def _skill_md(
    name: str | None = "pdf",
    description: str | None = "Reads PDFs",
    version: str | None = None,
) -> bytes:
    lines = ["---"]
    if name is not None:
        lines.append(f"name: {name}")
    if description is not None:
        lines.append(f"description: {description}")
    if version is not None:
        lines.append(f"version: {version}")
    lines += ["---", "# Body"]
    return "\n".join(lines).encode()


def _request(**overrides) -> SkillRegistrationRequest:
    data = {"name": "pdf", "description": "d", "skill_md_url": _RAW_URL}
    data.update(overrides)
    return SkillRegistrationRequest(**data)


class TestSkillMdFolderName:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (_RAW_URL, "pdf"),
            (_ROOT_URL, None),
            ("https://raw.githubusercontent.com/o/r/" + "a" * 40 + "/pdf/SKILL.md", "pdf"),
            ("https://raw.githubusercontent.com/o/r/" + "a" * 40 + "/SKILL.md", None),
            ("https://github.example.com/o/r/blob/main/a/pdf/SKILL.md", "pdf"),
            ("https://gitlab.com/g/r/-/raw/main/skills/pdf/SKILL.md", "pdf"),
            ("https://gitlab.com/g/r/-/raw/main/SKILL.md", None),
            (
                "https://gitlab.com/api/v4/projects/g%2Fr/repository/files/s%2Fpdf%2FSKILL.md/raw?ref=main",
                "pdf",
            ),
            ("https://example.com/skills/pdf/SKILL.md", "pdf"),
            ("https://example.com/SKILL.md", None),
        ],
    )
    def test_folder(self, url: str, expected: str | None) -> None:
        assert skill_md_folder_name(url) == expected


class TestFolderNameEdgeCases:
    def test_gitlab_query_cannot_set_the_folder(self) -> None:
        url = "https://gitlab.com/g/r/-/raw/main/anything/SKILL.md?x=/pdf/y"
        assert skill_md_folder_name(url) == "anything"

    def test_tag_ref_at_repository_root_has_no_folder(self) -> None:
        url = "https://raw.githubusercontent.com/o/r/refs/tags/v1/SKILL.md"
        assert skill_md_folder_name(url) is None


class TestReadRegistrationFrontmatter:
    def test_does_not_fall_back_to_heading_or_paragraph(self) -> None:
        result = read_registration_frontmatter("# Title\n\nSome paragraph.")
        assert (result.has_block, result.name, result.description) == (False, None, None)

    def test_ignores_yaml_fence(self) -> None:
        result = read_registration_frontmatter("# T\n```yaml\nname: x\n```\n")
        assert result.has_block is False

    def test_blank_description_is_none(self) -> None:
        result = read_registration_frontmatter("---\nname: pdf\ndescription: '   '\n---\n")
        assert result.description is None

    def test_reads_nested_metadata_version(self) -> None:
        result = read_registration_frontmatter("---\nname: a\nmetadata:\n  version: '2.1'\n---\n")
        assert result.version == "2.1"

    def test_top_level_version_wins_over_nested(self) -> None:
        text = "---\nversion: '1.0'\nmetadata:\n  version: '2.1'\n---\n"
        assert read_registration_frontmatter(text).version == "1.0"

    def test_rejected_yaml_is_unparsed(self) -> None:
        result = read_registration_frontmatter("---\nname: &a x\ndescription: *a\n---\n")
        assert (result.has_block, result.parsed) == (True, False)


class TestValidateSkillMdFrontmatter:
    def test_valid_returns_version(self) -> None:
        assert (
            _validate_skill_md_frontmatter(_skill_md(version="1.2.0"), _RAW_URL, "pdf") == "1.2.0"
        )

    def test_valid_without_version_returns_none(self) -> None:
        assert _validate_skill_md_frontmatter(_skill_md(), _RAW_URL, "pdf") is None

    def test_rejects_name_that_differs_from_folder(self) -> None:
        with pytest.raises(SkillValidationError, match="must match the folder"):
            _validate_skill_md_frontmatter(_skill_md(name="other"), _RAW_URL, "pdf")

    def test_rejects_name_differing_only_by_case(self) -> None:
        with pytest.raises(SkillValidationError, match="must match the folder"):
            _validate_skill_md_frontmatter(_skill_md(name="PDF"), _RAW_URL, "pdf")

    def test_rejects_missing_name(self) -> None:
        with pytest.raises(SkillValidationError, match="'name' is missing"):
            _validate_skill_md_frontmatter(_skill_md(name=None), _RAW_URL, "pdf")

    def test_rejects_missing_description(self) -> None:
        with pytest.raises(SkillValidationError, match="'description'"):
            _validate_skill_md_frontmatter(_skill_md(description=None), _RAW_URL, "pdf")

    def test_rejects_blank_description(self) -> None:
        with pytest.raises(SkillValidationError, match="'description'"):
            _validate_skill_md_frontmatter(_skill_md(description="''"), _RAW_URL, "pdf")

    def test_reports_both_problems_together(self) -> None:
        with pytest.raises(SkillValidationError) as exc:
            _validate_skill_md_frontmatter(
                _skill_md(name="other", description=None), _RAW_URL, "pdf"
            )
        assert "must match the folder" in str(exc.value)
        assert "'description'" in str(exc.value)

    def test_rejects_document_without_frontmatter(self) -> None:
        with pytest.raises(SkillValidationError, match="frontmatter"):
            _validate_skill_md_frontmatter(b"# pdf\n\nReads PDFs.", _RAW_URL, "pdf")

    def test_rejects_invalid_utf8(self) -> None:
        with pytest.raises(SkillValidationError, match="UTF-8"):
            _validate_skill_md_frontmatter(b"\xff\xfe", _RAW_URL, "pdf")

    def test_rejects_overlong_version(self) -> None:
        with pytest.raises(SkillValidationError, match="version"):
            _validate_skill_md_frontmatter(_skill_md(version="1" * 33), _RAW_URL, "pdf")

    def test_rejects_name_that_differs_from_registry_name(self) -> None:
        with pytest.raises(SkillValidationError, match="could not list it"):
            _validate_skill_md_frontmatter(_skill_md(), _RAW_URL, "my-pdf")

    def test_rejects_ambiguous_yaml_value(self) -> None:
        with pytest.raises(SkillValidationError, match="read differently"):
            _validate_skill_md_frontmatter(_skill_md(description="yes"), _RAW_URL, "pdf")

    def test_rejects_frontmatter_over_the_extension_size_limit(self) -> None:
        big = b"---\nname: pdf\ndescription: d\nx: " + b"a" * 9000 + b"\n---\n"
        with pytest.raises(SkillValidationError, match="8 KB"):
            _validate_skill_md_frontmatter(big, _RAW_URL, "pdf")

    def test_rejects_non_mapping_metadata(self) -> None:
        text = b"---\nname: pdf\ndescription: d\nmetadata: x\n---\n"
        with pytest.raises(SkillValidationError, match="Agent Skills format"):
            _validate_skill_md_frontmatter(text, _RAW_URL, "pdf")

    def test_rejects_version_with_control_characters(self) -> None:
        text = b'---\nname: pdf\ndescription: d\nversion: "1\\n2"\n---\n'
        with pytest.raises(SkillValidationError, match="control characters"):
            _validate_skill_md_frontmatter(text, _RAW_URL, "pdf")

    def test_root_level_skill_md_skips_the_name_check(self) -> None:
        assert (
            _validate_skill_md_frontmatter(_skill_md(name="anything"), _ROOT_URL, "anything")
            is None
        )

    def test_root_level_skill_md_still_needs_a_description(self) -> None:
        with pytest.raises(SkillValidationError, match="'description'"):
            _validate_skill_md_frontmatter(_skill_md(description=None), _ROOT_URL, "pdf")


class TestCheckSkillMdFrontmatterSetting:
    @pytest.fixture
    def enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )

    def test_off_by_default(self) -> None:
        from registry.core.config import Settings

        assert Settings.model_fields["skill_frontmatter_validation_enabled"].default is False

    def test_off_accepts_what_validation_would_reject(self) -> None:
        bad = _skill_md(name="other", description=None, version="1.2.0")
        assert _check_skill_md_frontmatter(bad, _RAW_URL, "my-pdf") == "1.2.0"

    def test_off_accepts_a_file_with_no_frontmatter(self) -> None:
        assert _check_skill_md_frontmatter(b"# pdf\n", _RAW_URL, "pdf") is None

    def test_off_accepts_invalid_utf8(self) -> None:
        assert _check_skill_md_frontmatter(b"\xff\xfe", _RAW_URL, "pdf") is None

    def test_off_ignores_an_overlong_version(self) -> None:
        assert _check_skill_md_frontmatter(_skill_md(version="1" * 33), _RAW_URL, "pdf") is None

    def test_on_rejects(self, enabled: None) -> None:
        with pytest.raises(SkillValidationError, match="must match the folder"):
            _check_skill_md_frontmatter(_skill_md(name="other"), _RAW_URL, "pdf")

    def test_on_returns_version(self, enabled: None) -> None:
        assert _check_skill_md_frontmatter(_skill_md(version="1.2.0"), _RAW_URL, "pdf") == "1.2.0"


class TestHookFailure:
    @staticmethod
    async def _integrity(enabled: bool, monkeypatch: pytest.MonkeyPatch):
        from registry.services import skill_service

        monkeypatch.setattr(skill_service.settings, "skill_frontmatter_validation_enabled", enabled)

        async def fake_fetch(*args, **kwargs):
            return _skill_md()

        def broken(_: bytes) -> None:
            raise RuntimeError("boom")

        with (
            patch.object(skill_service, "_fetch_bytes_for_hash", fake_fetch),
            patch.object(skill_service, "_hash_resource_files", AsyncMock(return_value=([], []))),
        ):
            return await skill_service._compute_content_integrity(
                _RAW_URL, None, skill_md_check=broken
            )

    @pytest.mark.asyncio
    async def test_unexpected_error_keeps_the_baseline_when_validation_is_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert await self._integrity(False, monkeypatch) is not None

    @pytest.mark.asyncio
    async def test_unexpected_error_is_refused_when_validation_is_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(SkillValidationError, match="could not be checked"):
            await self._integrity(True, monkeypatch)


class TestApplyFrontmatterVersion:
    def test_fills_when_request_has_none(self) -> None:
        assert _apply_frontmatter_version(_request(), "1.2.0").version == "1.2.0"

    def test_request_version_wins(self) -> None:
        assert _apply_frontmatter_version(_request(version="9.9"), "1.2.0").version == "9.9"

    def test_request_metadata_version_wins(self) -> None:
        request = _request(metadata={"version": "3.0"})
        assert _apply_frontmatter_version(request, "1.2.0").version is None

    def test_no_frontmatter_version_leaves_request(self) -> None:
        request = _request()
        assert _apply_frontmatter_version(request, None) is request

    def test_warns_when_values_differ(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            _apply_frontmatter_version(_request(version="9.9"), "1.2.0")
        assert "differs from SKILL.md frontmatter version" in caplog.text


_CREATE_ISSUE = ToolReference(tool_name="create_issue", server_path="/github")


def _listing(
    allowed_tools: object,
) -> ContentIntegrity:
    return ContentIntegrity(
        composite_hash="c" * 64, skill_md_frontmatter={"allowed-tools": allowed_tools}
    )


class TestListedRegistryTools:
    @pytest.mark.parametrize(
        "listed",
        [
            "github/create_issue",
            "/github/create_issue",
            "mcp__github__create_issue",
            "Read, github/create_issue, Bash(git add *)",
            "Bash(scripts/run.sh *) mcp__github__create_issue github/create_issue",
            ["Read", "github/create_issue"],
        ],
    )
    def test_reads_tools_that_name_a_server(self, listed: object) -> None:
        assert _listed_registry_tools(_listing(listed)) == [_CREATE_ISSUE]

    @pytest.mark.parametrize(
        "listed",
        [
            None,
            "",
            5,
            [],
            {"github/x": "y"},
            [{"github/x": "y"}],
            "Read Bash(git:*)",
            "mcp__github",
            "mcp__github__*",
            "github/*",
            "/x",
        ],
    )
    def test_ignores_everything_else(self, listed: object) -> None:
        assert _listed_registry_tools(_listing(listed)) == []

    def test_keeps_at_most_the_limit_and_logs_it(self, caplog: pytest.LogCaptureFixture) -> None:
        listed = [f"github/tool_{i}" for i in range(MAX_SKILL_TOOLS + 1)]
        tools = _listed_registry_tools(_listing(listed))
        assert [t.tool_name for t in tools] == [f"tool_{i}" for i in range(MAX_SKILL_TOOLS)]
        assert "keeping the first" in caplog.text

    def test_request_over_the_limit_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="allowed_tools"):
            _request(allowed_tools=[_CREATE_ISSUE] * (MAX_SKILL_TOOLS + 1))

    def test_stored_card_over_the_limit_is_trimmed(self, caplog: pytest.LogCaptureFixture) -> None:
        card = SkillCard(
            path="/skills/triage",
            name="triage",
            description="Triage issues",
            skill_md_url="https://example.com/SKILL.md",
            allowed_tools=[_CREATE_ISSUE] * (MAX_SKILL_TOOLS + 1),
        )
        assert len(card.allowed_tools) == MAX_SKILL_TOOLS
        assert "/skills/triage has 101 allowed_tools" in caplog.text

    def test_no_baseline_or_no_frontmatter(self) -> None:
        assert _listed_registry_tools(None) == []
        assert _listed_registry_tools(ContentIntegrity(composite_hash="c" * 64)) == []


class TestRegisterSkill:
    @staticmethod
    async def _register(
        skill_md: bytes,
        request: SkillRegistrationRequest,
        integrity_fetch_fails: bool = False,
        integrity: ContentIntegrity | None = None,
    ) -> tuple[SkillCard | None, AsyncMock]:
        service = SkillService()
        service._repo = AsyncMock()
        service._repo.find_by_id.return_value = None
        service._repo.create.side_effect = lambda skill: skill
        service._search_repo = AsyncMock()

        async def fake_integrity(*args, skill_md_check=None, **kwargs):
            if integrity_fetch_fails:
                return None
            if skill_md_check is not None:
                skill_md_check(skill_md)
            return integrity

        validation = {
            "valid": True,
            "content_version": "abc",
            "content_updated_at": None,
        }
        with (
            patch(
                "registry.services.skill_service._validate_skill_md_url",
                AsyncMock(return_value=validation),
            ),
            patch(
                "registry.services.skill_service._discover_skill_resources",
                AsyncMock(return_value=None),
            ),
            patch(
                "registry.services.skill_service._compute_content_integrity",
                fake_integrity,
            ),
        ):
            try:
                return await service.register_skill(request, owner="u"), service._repo
            except SkillValidationError:
                service._repo.create.assert_not_called()
                raise

    @pytest.mark.asyncio
    async def test_stores_frontmatter_version_when_request_has_none(self) -> None:
        skill, _ = await self._register(_skill_md(version="1.2.0"), _request())
        assert skill.metadata.version == "1.2.0"

    @pytest.mark.asyncio
    async def test_keeps_request_version(self) -> None:
        skill, _ = await self._register(_skill_md(version="1.2.0"), _request(version="9.9"))
        assert skill.metadata.version == "9.9"

    @pytest.mark.asyncio
    async def test_stores_listed_tools_when_request_has_none(self) -> None:
        skill, _ = await self._register(
            _skill_md(), _request(), integrity=_listing("github/create_issue Read")
        )
        assert skill.allowed_tools == [_CREATE_ISSUE]

    @pytest.mark.asyncio
    async def test_keeps_request_tools(self) -> None:
        by_hand = ToolReference(tool_name="get_me", server_path="/github")
        skill, _ = await self._register(
            _skill_md(),
            _request(allowed_tools=[by_hand]),
            integrity=_listing("github/create_issue"),
        )
        assert skill.allowed_tools == [by_hand]

    @pytest.mark.asyncio
    async def test_failed_baseline_fetch_is_refused_when_validation_is_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )
        with pytest.raises(SkillValidationError, match="could not be fetched"):
            await self._register(_skill_md(), _request(), integrity_fetch_fails=True)

    @pytest.mark.asyncio
    async def test_failed_baseline_fetch_is_tolerated_when_validation_is_off(self) -> None:
        skill, _ = await self._register(_skill_md(), _request(), integrity_fetch_fails=True)
        assert skill.name == "pdf"

    @pytest.mark.asyncio
    async def test_mismatched_name_is_saved_when_validation_is_off(self) -> None:
        skill, _ = await self._register(_skill_md(name="other"), _request())
        assert skill.name == "pdf"

    @pytest.mark.asyncio
    async def test_mismatched_name_is_refused_before_saving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )
        with pytest.raises(SkillValidationError, match="must match the folder"):
            await self._register(_skill_md(name="other"), _request())


class TestUpdateSkillVersion:
    def _existing(
        self,
        version: str | None = None,
        author: str | None = "a",
    ) -> SkillCard:
        return SkillCard(
            path="/skills/pdf",
            name="pdf",
            description="d",
            skill_md_url=_RAW_URL,
            metadata={"version": version, "author": author} if (version or author) else None,
        )

    def test_fills_from_frontmatter(self) -> None:
        updates: dict = {}
        _fill_update_version(self._existing(), updates, "2.0")
        assert updates["metadata"]["version"] == "2.0"

    def test_keeps_existing_metadata_fields(self) -> None:
        updates: dict = {}
        _fill_update_version(self._existing(), updates, "2.0")
        assert updates["metadata"]["author"] == "a"

    def test_stored_version_is_not_replaced(self) -> None:
        updates: dict = {}
        _fill_update_version(self._existing("1.0"), updates, "2.0")
        assert updates == {}

    def test_request_metadata_version_wins(self) -> None:
        updates = {"metadata": {"version": "3.0", "author": None, "extra": {}}}
        _fill_update_version(self._existing(), updates, "2.0")
        assert updates["metadata"]["version"] == "3.0"

    def test_request_metadata_without_version_gets_one(self) -> None:
        updates = {"metadata": {"version": None, "author": "b", "extra": {}}}
        _fill_update_version(self._existing(), updates, "2.0")
        assert updates["metadata"]["version"] == "2.0"

    def test_update_version_field_beats_a_stored_version(self) -> None:
        updates: dict = {"version": "5.0"}
        _fill_update_version(self._existing("1.0"), updates, "2.0")
        assert updates["metadata"]["version"] == "5.0"

    def test_update_version_field_is_stored_in_metadata(self) -> None:
        updates: dict = {"version": "5.0"}
        _fill_update_version(self._existing(), updates, "2.0")
        assert updates["metadata"]["version"] == "5.0"

    def test_nothing_to_fill(self) -> None:
        updates: dict = {}
        _fill_update_version(self._existing(), updates, None)
        assert updates == {}

    @pytest.mark.asyncio
    async def test_url_change_with_mismatched_name_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )
        service = SkillService()
        service._repo = AsyncMock()
        service._repo.get.return_value = self._existing()
        new_url = (
            "https://raw.githubusercontent.com/acme/skills/refs/heads/main/skills/new/SKILL.md"
        )

        async def fake_fetch(*args, **kwargs):
            return _skill_md(name="pdf")

        with (
            patch("registry.services.skill_service._is_safe_url", return_value=True),
            patch(
                "registry.services.skill_service._discover_skill_resources",
                AsyncMock(return_value=None),
            ),
            patch("registry.services.skill_service._fetch_bytes_for_hash", fake_fetch),
        ):
            with pytest.raises(SkillValidationError, match="must match the folder"):
                await service.update_skill("pdf", {"skill_md_url": new_url})
        service._repo.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_rename_with_url_change_is_checked_against_the_new_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "registry.services.skill_service.settings.skill_frontmatter_validation_enabled", True
        )
        service = SkillService()
        service._repo = AsyncMock()
        service._repo.get.return_value = self._existing()
        new_url = "https://raw.githubusercontent.com/acme/skills/refs/heads/v2/skills/pdf/SKILL.md"

        async def fake_fetch(*args, **kwargs):
            return _skill_md(name="pdf")

        with (
            patch("registry.services.skill_service._is_safe_url", return_value=True),
            patch(
                "registry.services.skill_service._discover_skill_resources",
                AsyncMock(return_value=None),
            ),
            patch("registry.services.skill_service._fetch_bytes_for_hash", fake_fetch),
            pytest.raises(SkillValidationError, match="could not list it"),
        ):
            await service.update_skill("pdf", {"skill_md_url": new_url, "name": "renamed"})
        service._repo.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_url_change_with_valid_frontmatter_stores_version(self) -> None:
        service = SkillService()
        service._repo = AsyncMock()
        service._search_repo = AsyncMock()
        service._repo.get.return_value = self._existing()
        service._repo.update.side_effect = lambda path, updates: self._existing()
        new_url = "https://raw.githubusercontent.com/acme/skills/refs/heads/v2/skills/pdf/SKILL.md"

        async def fake_fetch(*args, **kwargs):
            return _skill_md(name="pdf", version="2.0")

        with (
            patch("registry.services.skill_service._is_safe_url", return_value=True),
            patch(
                "registry.services.skill_service._discover_skill_resources",
                AsyncMock(return_value=None),
            ),
            patch("registry.services.skill_service._fetch_bytes_for_hash", fake_fetch),
        ):
            await service.update_skill("pdf", {"skill_md_url": new_url})
        saved = service._repo.update.call_args.args[1]
        assert saved["metadata"]["version"] == "2.0"
