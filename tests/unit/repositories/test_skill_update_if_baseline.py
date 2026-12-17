"""Issue #2200: a background result is written only to the baseline it checked."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from registry.repositories.documentdb.skill_repository import DocumentDBSkillRepository

pytestmark = [pytest.mark.unit]


def _repo(
    matched: int,
) -> tuple[DocumentDBSkillRepository, AsyncMock]:
    collection = AsyncMock()
    collection.update_one = AsyncMock(
        return_value=MagicMock(matched_count=matched, modified_count=matched)
    )
    repo = DocumentDBSkillRepository()
    repo._collection = collection
    repo.ensure_indexes = AsyncMock()
    return repo, collection


@pytest.mark.asyncio
class TestUpdateIfBaseline:
    async def test_filters_on_the_composite_hash(self) -> None:
        repo, collection = _repo(matched=1)

        updated = await repo.update_if_baseline(
            "/skills/pdf", "c" * 64, {"content_integrity.scan_status": "passed"}
        )

        assert updated is True
        query, update = collection.update_one.await_args.args
        assert query == {"_id": "/skills/pdf", "content_integrity.composite_hash": "c" * 64}
        assert update["$set"]["content_integrity.scan_status"] == "passed"
        assert "updated_at" in update["$set"]

    async def test_newer_baseline_is_not_updated(self) -> None:
        repo, _ = _repo(matched=0)

        assert await repo.update_if_baseline("/skills/pdf", "c" * 64, {"tags": []}) is False
