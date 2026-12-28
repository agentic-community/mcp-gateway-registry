"""Owner account ids reach the search documents and have indexes."""

from unittest.mock import (
    AsyncMock,
    MagicMock,
    patch,
)

import pytest

from registry.repositories.documentdb._owner_indexes import ensure_owner_indexes
from registry.repositories.documentdb.search_repository import (
    DocumentDBSearchRepository,
    _format_skill_result,
)
from registry.schemas.custom_entity_models import (
    CustomEntityRecord,
    CustomFieldDescriptor,
    CustomFieldType,
    CustomTypeDescriptor,
)
from registry.schemas.skill_models import SkillCard

OWNER_ID: str = "dana-account-id"


def _repo_with_collection() -> tuple[DocumentDBSearchRepository, MagicMock]:
    """Build a search repository whose collection is an in-memory mock."""
    repo = DocumentDBSearchRepository.__new__(DocumentDBSearchRepository)
    collection = MagicMock()
    collection.find_one = AsyncMock(return_value=None)
    collection.replace_one = AsyncMock()
    collection.update_one = AsyncMock()
    repo._collection = collection
    return repo, collection


@pytest.mark.unit
class TestSearchDocuments:
    """Skill and custom entity search documents carry owner_id."""

    @pytest.mark.asyncio
    async def test_skill_search_document_has_owner_id(self):
        repo, collection = _repo_with_collection()
        skill = SkillCard(
            path="/skills/dana-pdf",
            name="dana-pdf",
            description="PDF tools",
            skill_md_url="https://github.com/example/skills/blob/main/pdf/SKILL.md",
            visibility="private",
            owner="dana",
            owner_id=OWNER_ID,
            owner_provider="keycloak",
        )
        with patch.object(repo, "_embed_texts", AsyncMock(return_value=[[0.1]])):
            await repo.index_skill("/skills/dana-pdf", skill, is_enabled=True)

        document = collection.replace_one.await_args.args[1]
        assert document["owner"] == "dana"
        assert document["owner_id"] == OWNER_ID

    @pytest.mark.asyncio
    async def test_custom_entity_search_document_has_owner_id(self):
        repo, collection = _repo_with_collection()
        descriptor = CustomTypeDescriptor(
            name="workflow",
            fields=[CustomFieldDescriptor(name="title", datatype=CustomFieldType.STRING)],
        )
        record = CustomEntityRecord(
            path="/workflow/abc",
            entity_type="workflow",
            name="Dana Flow",
            owner="dana",
            owner_id=OWNER_ID,
        )
        with patch.object(repo, "_embed_texts", AsyncMock(return_value=[[0.1]])):
            await repo.index_custom_entity(record=record, descriptor=descriptor)

        document = collection.replace_one.await_args.args[1]
        assert document["owner"] == "dana"
        assert document["owner_id"] == OWNER_ID

    def test_skill_search_result_projects_owner_id(self):
        result = _format_skill_result(
            {"path": "/skills/x", "name": "x", "owner": "dana", "owner_id": OWNER_ID},
            0.5,
        )
        assert result["owner_id"] == OWNER_ID


@pytest.mark.unit
class TestOwnerIndexes:
    """ensure_owner_indexes builds two non-sparse indexes and never raises."""

    @pytest.mark.asyncio
    async def test_creates_owner_id_and_compound_index(self):
        collection = MagicMock()
        collection.create_index = AsyncMock()

        await ensure_owner_indexes(collection, "mcp_servers", "registered_by")

        calls = collection.create_index.await_args_list
        assert calls[0].args[0] == [("owner_id", 1)]
        assert calls[1].args[0] == [("registered_by", 1), ("owner_id", 1)]
        for call in calls:
            assert "sparse" not in call.kwargs

    @pytest.mark.asyncio
    async def test_failure_is_logged_not_raised(self):
        collection = MagicMock()
        collection.create_index = AsyncMock(side_effect=RuntimeError("rejected"))

        await ensure_owner_indexes(collection, "mcp_skills", "owner")

        assert collection.create_index.await_count == 2
