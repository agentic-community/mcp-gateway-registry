"""No entity delete may leave an orphaned search embedding.

An orphan is a vector document whose source registration is gone: search then
returns a hit that resolves to nothing, and the embedding keeps matching queries
forever. Issue #1145 fixed this by making every delete path remove the embedding
FIRST, through ``remove_from_search_index_with_retry``, and refuse the delete if
that removal cannot be confirmed.

That ordering is the invariant, and it only holds if the guarded removal is the
one that runs. Route handlers used to fire a second, unguarded
``search_repo.remove_entity(path)`` after the service returned, wrapped in
``except Exception: log.warning`` -- which cannot fix an orphan (the document is
already gone by then) but can hide the very failure the guarded call exists to
surface. These tests pin the ordering, the refusal, and the fact that a delete
performs exactly one, guarded removal.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = [pytest.mark.unit]


class _CallOrder:
    """Records the order in which the delete steps happen."""

    def __init__(self, deindex_result: Any = True) -> None:
        self.calls: list[str] = []
        self.deindex_result = deindex_result

    def search_repo(self) -> MagicMock:
        repo = MagicMock()

        async def _remove(path: str) -> Any:
            self.calls.append("deindex")
            if isinstance(self.deindex_result, Exception):
                raise self.deindex_result
            return self.deindex_result

        repo.remove_entity = AsyncMock(side_effect=_remove)
        return repo

    def record(self, name: str):
        async def _step(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(name)
            return 1

        return AsyncMock(side_effect=_step)


class TestServerDelete:
    """registry.services.server_service.ServerService.remove_server"""

    def _service(self, order: _CallOrder):
        from registry.services.server_service import ServerService

        service = ServerService()
        service._search_repo = order.search_repo()
        service._repo = MagicMock()
        service._repo.get = AsyncMock(return_value={"path": "/context7"})
        service._repo.delete_with_versions = order.record("delete_document")
        return service

    @pytest.mark.asyncio
    async def test_embedding_is_removed_before_the_document(self):
        """Reverse this order and a failed delete leaves a live embedding."""
        order = _CallOrder()

        assert await self._service(order).remove_server("/context7") is True
        assert order.calls == ["deindex", "delete_document"]

    @pytest.mark.asyncio
    async def test_unconfirmed_removal_refuses_the_delete(self):
        """Better a failed delete the operator retries than a silent orphan."""
        order = _CallOrder(deindex_result=False)

        assert await self._service(order).remove_server("/context7") is False
        # Retried, then given up on -- and crucially the document still stands.
        assert "delete_document" not in order.calls
        assert order.calls.count("deindex") > 1

    @pytest.mark.asyncio
    async def test_successful_delete_removes_the_embedding_once(self):
        """A second, unguarded removal would swallow the failure signal.

        Route handlers used to fire one after the service returned; on the happy
        path it was a no-op, and on the unhappy path it hid the failure.
        """
        order = _CallOrder()

        await self._service(order).remove_server("/context7")

        assert order.calls.count("deindex") == 1


class TestAgentDelete:
    """registry.services.agent_service.AgentService.delete_agent"""

    def _service(self, order: _CallOrder):
        from registry.schemas.agent_models import AgentCard
        from registry.services.agent_service import AgentService

        service = AgentService()
        service._search_repo = order.search_repo()
        service._repo = MagicMock()
        service._repo.get = AsyncMock(
            return_value=AgentCard.model_construct(name="code-reviewer", path="/code-reviewer")
        )
        service._repo.delete = order.record("delete_document")
        service.is_agent_enabled = AsyncMock(return_value=False)
        return service

    @pytest.mark.asyncio
    async def test_embedding_is_removed_before_the_document(self):
        order = _CallOrder()

        await self._service(order).delete_agent("/code-reviewer")

        assert order.calls == ["deindex", "delete_document"]

    @pytest.mark.asyncio
    async def test_unconfirmed_removal_refuses_the_delete(self):
        """The agent path signals refusal by raising, and must not delete."""
        order = _CallOrder(deindex_result=False)

        with pytest.raises(ValueError, match="search index"):
            await self._service(order).delete_agent("/code-reviewer")

        assert "delete_document" not in order.calls

    @pytest.mark.asyncio
    async def test_successful_delete_removes_the_embedding_once(self):
        order = _CallOrder()

        await self._service(order).delete_agent("/code-reviewer")

        assert order.calls.count("deindex") == 1


class TestRemovalIsRetriedNotAbandoned:
    """A transient store error must not become a permanent orphan."""

    @pytest.mark.asyncio
    async def test_transient_failure_is_retried_and_then_succeeds(self):
        from registry.services.search_index_cleanup import remove_from_search_index_with_retry

        attempts: list[int] = []

        async def _flaky(path: str) -> bool:
            attempts.append(1)
            if len(attempts) < 3:
                raise ConnectionError("documentdb unavailable")
            return True

        repo = MagicMock()
        repo.remove_entity = AsyncMock(side_effect=_flaky)

        removed = await remove_from_search_index_with_retry(
            repo, "/context7", entity_type="mcp_server", retry_delay_seconds=0
        )

        assert removed is True
        assert len(attempts) == 3

    @pytest.mark.asyncio
    async def test_persistent_failure_reports_failure_rather_than_pretending(self):
        from registry.services.search_index_cleanup import remove_from_search_index_with_retry

        repo = MagicMock()
        repo.remove_entity = AsyncMock(side_effect=ConnectionError("documentdb down"))

        removed = await remove_from_search_index_with_retry(
            repo, "/context7", entity_type="mcp_server", retry_delay_seconds=0
        )

        assert removed is False

    @pytest.mark.asyncio
    async def test_absent_embedding_counts_as_removed(self):
        """Delete must be idempotent: nothing to remove is success, not failure."""
        from registry.services.search_index_cleanup import remove_from_search_index_with_retry

        repo = MagicMock()
        repo.remove_entity = AsyncMock(return_value=True)

        assert (
            await remove_from_search_index_with_retry(
                repo, "/never-indexed", entity_type="mcp_server", retry_delay_seconds=0
            )
            is True
        )
