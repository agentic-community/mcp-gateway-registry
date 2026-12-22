"""Per-tool search documents (knowledge-graph search, Phase 1).

Each model-visible tool gets its own document, embedded with its server's
context, and tools are ranked by their own score instead of by keyword overlap
inside their server's hit.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from registry.core.config import embedding_config, settings
from registry.repositories.documentdb.search_repository import (
    DocumentDBSearchRepository,
    _rank_tool_documents,
    _searches_tool_documents,
)
from registry.repositories.documentdb.tool_search import (
    build_tool_documents,
    tool_document_id,
    tool_keyword_score,
)

pytestmark = pytest.mark.unit

_LEDGER = {
    "server_name": "Ledgerline",
    "description": "General ledger and month-end close",
    "tags": ["finance", "accounting"],
    "status": "active",
    "tool_list": [
        {
            "name": "search",
            "description": "Search records",
            "inputSchema": {"type": "object", "properties": {"query": {}, "limit": {}}},
        },
        {"name": "lock_period", "description": "Lock an accounting period"},
    ],
}
_PEOPLE = {
    "server_name": "PeopleHub",
    "description": "Employee records and time off",
    "tags": ["hr"],
    "tool_list": [{"name": "search", "description": "Search records"}],
}


def _cursor(items: list[dict]) -> MagicMock:
    cursor = MagicMock()
    cursor.limit = MagicMock(return_value=cursor)
    cursor.to_list = AsyncMock(return_value=list(items))
    return cursor


def _tool_collection(stored: list[dict] | None = None) -> MagicMock:
    """A tool collection holding ``stored`` documents, recording writes."""
    collection = MagicMock()
    collection.find = MagicMock(return_value=_cursor(stored or []))
    collection.bulk_write = AsyncMock()
    collection.delete_many = AsyncMock(return_value=MagicMock(deleted_count=0))
    collection.distinct = AsyncMock(
        return_value=sorted({doc["server_path"] for doc in stored or [] if "server_path" in doc})
    )
    return collection


def _repo(tool_collection: MagicMock) -> DocumentDBSearchRepository:
    repo = DocumentDBSearchRepository.__new__(DocumentDBSearchRepository)
    repo._tool_collection = tool_collection
    repo._embedding_unavailable = False
    repo._tool_documents_complete = True
    repo._tool_documents_next_check = 0.0
    return repo


def _written(collection: MagicMock) -> list[dict]:
    """The documents passed to bulk_write."""
    return [operation._doc for operation in collection.bulk_write.await_args.args[0]]


class TestBuildToolDocuments:
    def test_one_document_per_named_tool_with_server_context(self):
        tools = [*_LEDGER["tool_list"], {"name": "", "description": "nameless"}]

        documents = build_tool_documents("/ledgerline", _LEDGER, tools, is_enabled=True)

        assert [doc["_id"] for doc in documents] == [
            tool_document_id("/ledgerline", "search"),
            tool_document_id("/ledgerline", "lock_period"),
        ]
        text = documents[0]["text_for_embedding"]
        assert text.startswith("search Search records Parameters: query, limit")
        assert "Server: Ledgerline" in text and "Tags: finance, accounting" in text

    def test_copies_of_a_generic_tool_get_different_text(self):
        ledger = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"][:1], True)
        people = build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)

        assert ledger[0]["text_for_embedding"] != people[0]["text_for_embedding"]
        assert ledger[0]["content_hash"] != people[0]["content_hash"]

    def test_server_state_is_copied_so_the_status_filter_hides_its_tools(self):
        draft = {**_LEDGER, "status": "draft"}

        documents = build_tool_documents("/ledgerline", draft, _LEDGER["tool_list"], False)

        assert {(doc["is_enabled"], doc["status"]) for doc in documents} == {(False, "draft")}

    def test_server_tags_are_not_stored_as_entity_tags(self):
        """Tag browsing and search_by_tags read ``tags``; tools must not show up there."""
        documents = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)

        assert all("tags" not in doc for doc in documents)


class TestKeywordScore:
    def test_name_outweighs_description_outweighs_server(self):
        doc = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"][1:], True)[0]

        assert tool_keyword_score(doc, ["lock"]) == 3.0 + 2.0
        assert tool_keyword_score(doc, ["accounting"]) == 2.0 + 1.0
        assert tool_keyword_score(doc, ["ledgerline"]) == 1.5
        assert tool_keyword_score(doc, ["weather"]) == 0.0


class TestRankToolDocuments:
    @staticmethod
    def _docs() -> list[dict]:
        documents = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)
        documents += build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)
        vectors = {"search": [1.0, 0.0], "lock_period": [0.0, 1.0]}
        for doc in documents:
            doc["embedding"] = vectors[doc["tool_name"]]
        documents[2]["embedding"] = [0.9, 0.1]
        return documents

    def test_ranks_tools_by_their_own_similarity_and_keeps_the_budget(self):
        results = _rank_tool_documents(self._docs(), [0.0, 1.0], [], limit=2)

        assert [(r["server_path"], r["tool_name"]) for r in results] == [
            ("/ledgerline", "lock_period"),
            ("/peoplehub", "search"),
        ]
        assert results[0]["entity_type"] == "tool"
        assert results[0]["similarity_score"] == pytest.approx(1.0)

    def test_a_query_naming_the_server_picks_that_copy_of_a_generic_tool(self):
        """The server is in each copy's text, so naming it moves both signals."""
        documents = self._docs()
        query = [0.9, 0.1]  # closest to the PeopleHub copy, as its server context makes it

        results = _rank_tool_documents(documents, query, ["peoplehub", "search"], 2)

        assert [(r["server_path"], r["tool_name"]) for r in results] == [
            ("/peoplehub", "search"),
            ("/ledgerline", "search"),
        ]

    def test_equal_keyword_scores_do_not_rank_by_storage_order(self):
        """Every copy matches "search" equally, so similarity has to decide."""
        documents = [
            {"_id": f"/s{i}#search", "tool_name": "search", "embedding": [1.0, float(i)]}
            for i in range(20)
        ]

        first = _rank_tool_documents(documents, [1.0, 0.0], ["search"], 5)
        second = _rank_tool_documents(documents[::-1], [1.0, 0.0], ["search"], 5)

        assert first == second
        assert first[0]["similarity_score"] == 1.0

    def test_legacy_fusion_ranks_the_same_way(self, monkeypatch):
        monkeypatch.setattr(settings, "search_fusion_method", "legacy")

        results = _rank_tool_documents(self._docs(), [0.0, 1.0], [], limit=1)

        assert results[0]["tool_name"] == "lock_period"
        assert 0.0 <= results[0]["relevance_score"] <= 1.0


class TestSearchScope:
    @pytest.mark.parametrize(
        ("entity_types", "expected"),
        [(None, True), (["mcp_server", "tool"], True), (["tool"], True), (["mcp_server"], False)],
    )
    def test_tools_come_from_documents_only_when_asked_for(self, entity_types, expected):
        assert _searches_tool_documents(entity_types) is expected

    def test_switched_off_never_uses_tool_documents(self, monkeypatch):
        monkeypatch.setattr(settings, "search_tool_documents_enabled", False)

        assert _searches_tool_documents(None) is False


class TestSyncToolDocuments:
    @pytest.mark.asyncio
    async def test_reuses_unchanged_vectors_embeds_the_rest_in_one_batch_and_drops_removed(self):
        current = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)
        stored = [
            {
                "_id": current[0]["_id"],
                "content_hash": current[0]["content_hash"],
                "embedding": [7],
                "embedding_metadata": embedding_config.get_embedding_metadata(),
            },
            {"_id": current[1]["_id"], "content_hash": "stale", "embedding": [8]},
        ]
        collection = _tool_collection(stored)
        repo = _repo(collection)
        repo._embed_texts = AsyncMock(return_value=[[9.0]])

        await repo._sync_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], False)

        repo._embed_texts.assert_awaited_once()
        assert len(repo._embed_texts.await_args.args[0]) == 1
        written = {doc["tool_name"]: doc for doc in _written(collection)}
        assert written["search"]["embedding"] == [7]
        assert written["lock_period"]["embedding"] == [9.0]
        assert {doc["is_enabled"] for doc in written.values()} == {False}
        collection.delete_many.assert_awaited_once_with(
            {"server_path": "/ledgerline", "_id": {"$nin": [doc["_id"] for doc in current]}}
        )

    @pytest.mark.asyncio
    async def test_a_vector_from_another_model_of_the_same_size_is_replaced(self):
        current = build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)
        metadata = {**embedding_config.get_embedding_metadata(), "model": "another-model"}
        collection = _tool_collection(
            [{**current[0], "embedding": [7], "embedding_metadata": metadata}]
        )
        repo = _repo(collection)
        repo._embed_texts = AsyncMock(return_value=[[9.0]])

        await repo._sync_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)

        assert [doc["embedding"] for doc in _written(collection)] == [[9.0]]

    @pytest.mark.asyncio
    async def test_a_failed_batch_is_retried_one_tool_at_a_time(self):
        collection = _tool_collection()
        repo = _repo(collection)
        repo._embed_texts = AsyncMock(return_value=None)
        repo._embed_with_trim_retry = AsyncMock(side_effect=[[1.0], []])

        await repo._sync_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)

        assert [doc["embedding"] for doc in _written(collection)] == [[1.0], []]

    @pytest.mark.asyncio
    async def test_failures_are_logged_not_raised(self, caplog):
        collection = _tool_collection()
        collection.bulk_write.side_effect = RuntimeError("db down")
        repo = _repo(collection)
        repo._embed_texts = AsyncMock(return_value=[[1.0], [2.0]])

        await repo._sync_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)

        assert "Failed to index tool documents for server '/ledgerline'" in caplog.text

    @pytest.mark.asyncio
    async def test_switched_off_writes_nothing(self, monkeypatch):
        monkeypatch.setattr(settings, "search_tool_documents_enabled", False)
        collection = _tool_collection()

        await _repo(collection)._sync_tool_documents("/ledgerline", _LEDGER, [], True)

        collection.find.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unchanged_server", [False, True])
    async def test_index_server_syncs_tools_whether_or_not_the_server_changed(
        self, unchanged_server
    ):
        repo = _repo(_tool_collection())
        main = MagicMock()
        main.find_one = AsyncMock(return_value=None)
        main.replace_one = AsyncMock()
        repo._collection = main
        repo._embed_with_trim_retry = AsyncMock(return_value=[0.1])
        repo._sync_tool_documents = AsyncMock()
        if unchanged_server:
            await repo.index_server("/ledgerline", _LEDGER, is_enabled=True)
            main.find_one = AsyncMock(
                return_value={**main.replace_one.await_args.args[1], "is_enabled": True}
            )
            repo._sync_tool_documents.reset_mock()

        await repo.index_server(
            "/ledgerline", _LEDGER, is_enabled=True, skip_if_unchanged=unchanged_server
        )

        repo._sync_tool_documents.assert_awaited_once()
        assert repo._sync_tool_documents.await_args.args[0] == "/ledgerline"


class TestClientSideSearch:
    @staticmethod
    def _repo_with_server(tool_documents: list[dict]) -> DocumentDBSearchRepository:
        server = {
            "_id": "/ledgerline",
            "path": "/ledgerline",
            "entity_type": "mcp_server",
            "name": "Ledgerline",
            "description": "General ledger",
            "embedding": [1.0, 0.0],
            "tools": [{"name": "lock_period", "description": "Lock an accounting period"}],
        }
        main = MagicMock()
        main.find = MagicMock(return_value=_cursor([server]))
        repo = _repo(_tool_collection(tool_documents))
        repo._collection = main
        return repo

    @pytest.mark.asyncio
    async def test_tools_come_from_tool_documents_when_they_exist(self):
        documents = build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)
        documents[0]["embedding"] = [1.0, 0.0]
        repo = self._repo_with_server(documents)

        results = await repo._client_side_search(
            "lock period", [1.0, 0.0], ["mcp_server", "tool"], 10
        )

        assert [(t["server_path"], t["tool_name"]) for t in results["tools"]] == [
            ("/peoplehub", "search")
        ]
        assert results["servers"][0]["path"] == "/ledgerline"

    @pytest.mark.asyncio
    async def test_without_tool_documents_tools_are_lifted_from_server_hits(self):
        repo = self._repo_with_server([])

        results = await repo._client_side_search(
            "lock period", [1.0, 0.0], ["mcp_server", "tool"], 10
        )

        assert [(t["server_path"], t["tool_name"]) for t in results["tools"]] == [
            ("/ledgerline", "lock_period")
        ]


class TestUpgradeFromAnIndexWithoutToolDocuments:
    """Only servers indexed since the upgrade have tool documents."""

    @staticmethod
    def _repo_with_servers(paths: list[str]) -> DocumentDBSearchRepository:
        documents = build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)
        repo = _repo(_tool_collection(documents))
        repo._tool_documents_complete = False
        repo._collection = MagicMock()
        repo._collection.find = MagicMock(return_value=_cursor([{"_id": path} for path in paths]))
        return repo

    @pytest.mark.asyncio
    async def test_waits_until_every_server_has_tool_documents(self):
        repo = self._repo_with_servers(["/ledgerline", "/peoplehub"])

        assert await repo._uses_tool_documents(None) is False

    @pytest.mark.asyncio
    async def test_starts_once_the_last_server_is_indexed_and_stops_checking(self):
        repo = self._repo_with_servers(["/peoplehub"])

        assert await repo._uses_tool_documents(None) is True
        assert await repo._uses_tool_documents(None) is True
        repo._collection.find.assert_called_once()

    @pytest.mark.asyncio
    async def test_does_not_check_again_on_every_search(self):
        repo = self._repo_with_servers(["/ledgerline", "/peoplehub"])

        await repo._uses_tool_documents(None)
        await repo._uses_tool_documents(None)

        repo._collection.find.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_failed_check_keeps_tools_from_server_hits(self):
        repo = self._repo_with_servers(["/peoplehub"])
        repo._tool_collection.distinct.side_effect = RuntimeError("db down")

        assert await repo._uses_tool_documents(None) is False

    @pytest.mark.asyncio
    async def test_a_search_keeps_the_tools_of_servers_that_are_waiting(self):
        documents = build_tool_documents("/peoplehub", _PEOPLE, _PEOPLE["tool_list"], True)
        documents[0]["embedding"] = [1.0, 0.0]
        repo = TestClientSideSearch._repo_with_server(documents)
        repo._tool_documents_complete = False

        results = await repo._client_side_search(
            "lock period", [1.0, 0.0], ["mcp_server", "tool"], 10
        )

        assert [t["server_path"] for t in results["tools"]] == ["/ledgerline"]


class TestVectorSearchTools:
    @pytest.mark.asyncio
    async def test_a_backend_without_vector_search_falls_back_to_client_side(self):
        collection = _tool_collection()
        collection.aggregate = MagicMock(side_effect=RuntimeError("$search is not supported"))

        with pytest.raises(RuntimeError, match=r"\$search"):
            await _repo(collection)._vector_search_tools([1.0], [], 6, {})

    @pytest.mark.asyncio
    async def test_other_errors_fall_back_to_tools_from_server_hits(self):
        collection = _tool_collection()
        collection.aggregate = MagicMock(side_effect=RuntimeError("connection reset"))

        assert await _repo(collection)._vector_search_tools([1.0], [], 6, {}) is None

    @pytest.mark.asyncio
    async def test_no_candidates_falls_back_to_tools_from_server_hits(self):
        collection = _tool_collection()
        collection.aggregate = MagicMock(return_value=_cursor([]))

        assert await _repo(collection)._vector_search_tools([1.0], [], 6, {}) is None

    @pytest.mark.asyncio
    async def test_keywords_rerank_the_vector_candidates_without_a_query_of_their_own(self):
        """A capped, unsorted keyword query would add an arbitrary set of tools."""
        documents = build_tool_documents("/ledgerline", _LEDGER, _LEDGER["tool_list"], True)
        for doc in documents:
            doc["embedding"] = [1.0, 0.0]
        collection = _tool_collection()
        collection.aggregate = MagicMock(return_value=_cursor(documents))

        results = await _repo(collection)._vector_search_tools([1.0, 0.0], ["lock"], 6, {})

        assert [r["tool_name"] for r in results] == ["lock_period", "search"]
        collection.find.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_status_filter_follows_the_vector_search(self):
        collection = _tool_collection()
        collection.aggregate = MagicMock(return_value=_cursor([]))
        status_filter = {"is_enabled": True}

        await _repo(collection)._vector_search_tools([1.0], [], 6, status_filter)

        pipeline = collection.aggregate.call_args.args[0]
        assert "$search" in pipeline[0]
        assert pipeline[1] == {"$match": status_filter}
