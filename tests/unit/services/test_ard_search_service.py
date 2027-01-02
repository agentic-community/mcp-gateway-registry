"""Unit tests for the ARD Registry adapter service (issue #1295).

Covers the pure helpers (filter mapping, pageToken, tag filter, score rescale,
ordering) and the access-scoping behavior of search_and_scope (restricted users
see a strict subset; the access-filtered count is reported).
"""

from unittest.mock import AsyncMock, patch

import pytest

from registry.services import ard_search_service as s
from registry.services.ard_search_service import ArdValidationError


class TestFilterToEngine:
    def test_none(self):
        assert s.filter_to_engine(None) == (None, None)

    def test_type_and_tags(self):
        assert s.filter_to_engine({"type": ["mcp_server"], "tags": ["finance"]}) == (
            ["mcp_server"],
            ["finance"],
        )

    def test_type_or_within_key(self):
        ent, _ = s.filter_to_engine({"type": ["server", "agent"]})
        assert ent == ["mcp_server", "a2a_agent"]

    def test_media_string_accepted(self):
        ent, _ = s.filter_to_engine({"type": "application/ai-skill"})
        assert ent == ["skill"]

    def test_unknown_key_raises(self):
        with pytest.raises(ArdValidationError):
            s.filter_to_engine({"bogus": "x"})

    def test_unknown_type_value_raises(self):
        with pytest.raises(ArdValidationError):
            s.filter_to_engine({"type": "not-a-type"})


class TestPageToken:
    def test_round_trip(self):
        assert s.decode_page_token(s.encode_page_token(40)) == 40

    def test_none_is_zero(self):
        assert s.decode_page_token(None) == 0

    def test_bad_token_raises(self):
        with pytest.raises(ArdValidationError):
            s.decode_page_token("!!not-base64!!")

    def test_negative_offset_raises(self):
        with pytest.raises(ArdValidationError):
            s.decode_page_token(s.encode_page_token(-5))


class TestTagFilter:
    def test_has_all_case_insensitive(self):
        assert s._has_all_tags(["Finance", "X"], ["finance"]) is True

    def test_missing_tag(self):
        assert s._has_all_tags(["x"], ["finance"]) is False

    def test_no_wanted_tags_passes(self):
        assert s._has_all_tags([], None) is True


class TestScoreRescale:
    def test_rescale_and_clamp(self):
        from registry.schemas.ard_models import ArdCatalogEntry

        entry = ArdCatalogEntry(
            identifier="urn:air:x:server:y",
            display_name="Y",
            type="application/mcp-server-card+json",
            url="http://x",
        )
        assert s._to_result(entry, 0.923, "http://src").score == 92
        assert s._to_result(entry, 0.0, "http://src").score == 0
        assert s._to_result(entry, 1.0, "http://src").score == 100
        assert s._to_result(entry, 2.0, "http://src").score == 100  # clamp


class TestParseFilterPairs:
    def test_repeated_key_accumulates(self):
        assert s._parse_filter_pairs(["type=server", "type=agent"]) == {"type": ["server", "agent"]}

    def test_single(self):
        assert s._parse_filter_pairs(["tags=finance"]) == {"tags": "finance"}

    def test_bad_pair_raises(self):
        with pytest.raises(ArdValidationError):
            s._parse_filter_pairs(["noequals"])


class TestSearchAndScopeAccessScoping:
    """search_and_scope must access-scope hits and report the filtered count."""

    async def test_restricted_user_sees_subset_and_counts_filtered(self):
        # Two server hits; the restricted user can access only one.
        raw = {
            "servers": [
                {
                    "path": "/allowed/",
                    "server_name": "Allowed",
                    "tags": [],
                    "relevance_score": 0.9,
                    "description": "a",
                },
                {
                    "path": "/denied/",
                    "server_name": "Denied",
                    "tags": [],
                    "relevance_score": 0.8,
                    "description": "b",
                },
            ],
            "agents": [],
            "skills": [],
        }
        mock_repo = AsyncMock()
        mock_repo.search = AsyncMock(return_value=raw)

        async def fake_access(path, name, ctx, **_kwargs):
            return path == "/allowed/"

        with (
            patch.object(s, "get_search_repository", return_value=mock_repo),
            patch.object(s, "user_can_access_server", side_effect=fake_access),
            patch.object(s, "_resolve_publisher_domain", return_value="reg.example.com"),
            patch.object(s, "_build_origin_map", AsyncMock(return_value=({}, []))),
        ):
            results, scoped_out, referrals = await s.search_and_scope(
                "q", None, None, 10, {"username": "u"}, "http://h/api/ard/search"
            )

        assert [r.display_name for r in results] == ["Allowed"]
        assert scoped_out == 1
        assert referrals == []
        assert results[0].score == 90
        assert results[0].source == "http://h/api/ard/search"
        assert results[0].type == "application/mcp-server-card+json"

    async def test_results_ordered_by_score_desc(self):
        raw = {
            "servers": [
                {"path": "/low/", "server_name": "Low", "tags": [], "relevance_score": 0.2},
                {"path": "/high/", "server_name": "High", "tags": [], "relevance_score": 0.95},
            ],
            "agents": [],
            "skills": [],
        }
        mock_repo = AsyncMock()
        mock_repo.search = AsyncMock(return_value=raw)
        with (
            patch.object(s, "get_search_repository", return_value=mock_repo),
            patch.object(s, "user_can_access_server", AsyncMock(return_value=True)),
            patch.object(s, "_resolve_publisher_domain", return_value="reg.example.com"),
            patch.object(s, "_build_origin_map", AsyncMock(return_value=({}, []))),
        ):
            results, _, _ = await s.search_and_scope(
                "q", None, None, 10, {}, "http://h/api/ard/search"
            )
        assert [r.display_name for r in results] == ["High", "Low"]


async def test_skill_hit_publishes_indexed_update_time():
    """ARD search publishes a skill's last-modified time from the search hit (issue #1952).

    The hit comes from the real formatter, so the test fails if the formatter
    and ARD search disagree on the field name.
    """
    from datetime import UTC, datetime

    from registry.repositories.documentdb.search_repository import DocumentDBSearchRepository

    doc = {
        "entity_type": "skill",
        "path": "/skills/pdf",
        "name": "pdf",
        "visibility": "public",
        "text_boost": 9.0,
        "metadata": {},
        "indexed_at": datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
    }
    raw = DocumentDBSearchRepository()._format_lexical_results([doc], 10)
    mock_repo = AsyncMock()
    mock_repo.search = AsyncMock(return_value=raw)
    with (
        patch.object(s, "get_search_repository", return_value=mock_repo),
        patch.object(s, "user_can_discover_asset", return_value=True),
        patch.object(s, "user_can_access_skill", AsyncMock(return_value=True)),
        patch.object(s, "_resolve_publisher_domain", return_value="reg.example.com"),
        patch.object(s, "_build_origin_map", AsyncMock(return_value=({}, []))),
    ):
        results, _, _ = await s.search_and_scope(
            "pdf", ["skill"], None, 10, {}, "http://h/api/ard/search"
        )

    assert results[0].updated_at == "2026-10-01T12:00:00Z"


class TestBrowseSkillsMapping:
    """browse() must read SkillCard.name and SkillCard.allowed_tools."""

    async def test_browse_maps_skill_name_and_allowed_tools(self):
        from registry.schemas.skill_models import SkillCard, ToolReference

        skill = SkillCard(
            path="/skills/pdf-processing",
            name="pdf-processing",
            description="Extract text from PDF files",
            skill_md_url="https://example.com/skills/pdf-processing/SKILL.md",
            allowed_tools=[
                ToolReference(tool_name="Read"),
                ToolReference(tool_name="Write"),
            ],
            tags=["pdf", "docs"],
        )
        mock_skill_repo = AsyncMock()
        mock_skill_repo.list_filtered = AsyncMock(return_value=[skill])
        with (
            patch.object(s, "get_skill_repository", return_value=mock_skill_repo),
            patch.object(s, "_resolve_publisher_domain", return_value="reg.example.com"),
        ):
            entries, total = await s.browse(
                ["type=skill"],
                "identifier",
                0,
                10,
                {"username": "admin", "is_admin": True},
                "https://reg.example.com",
            )

        assert total == 1
        assert (entries[0].display_name, entries[0].capabilities) == (
            "pdf-processing",
            ["Read", "Write"],
        )

    async def test_browse_orders_skills_by_name_not_path(self):
        from registry.schemas.skill_models import SkillCard

        server_repo = AsyncMock()
        server_repo.find_with_filter = AsyncMock(
            return_value={"/alpha": {"server_name": "Alpha", "is_enabled": True}}
        )
        agent_repo = AsyncMock()
        agent_repo.find_with_filter = AsyncMock(
            return_value={"/gamma": {"name": "Gamma", "is_enabled": True}}
        )
        skill = SkillCard(
            path="/skills/beta",
            name="beta",
            description="Beta skill",
            skill_md_url="https://example.com/skills/beta/SKILL.md",
        )
        skill_repo = AsyncMock()
        skill_repo.list_filtered = AsyncMock(return_value=[skill])
        with (
            patch.object(s, "get_server_repository", return_value=server_repo),
            patch.object(s, "get_agent_repository", return_value=agent_repo),
            patch.object(s, "get_skill_repository", return_value=skill_repo),
            patch.object(s, "_resolve_publisher_domain", return_value="reg.example.com"),
        ):
            entries, total = await s.browse(
                [],
                "displayName",
                0,
                10,
                {"username": "admin", "is_admin": True},
                "https://reg.example.com",
            )

        assert total == 3
        assert [e.display_name for e in entries] == ["Alpha", "beta", "Gamma"]
