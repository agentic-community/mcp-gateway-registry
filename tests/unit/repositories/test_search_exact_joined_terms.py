"""Exact matches for hyphenated and dotted query terms rank first (issue #2184).

The change must not alter any query that has no joined term, nor any query
when SEARCH_EXACT_TERM_FIRST_ENABLED is false. Most tests here pin that, the
rest pin the new ordering on each of the three search paths.
"""

import logging
import re
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from registry.core.config import settings
from registry.repositories.documentdb.search_repository import (
    MAX_JOINED_TERMS,
    DocumentDBSearchRepository,
    _apply_exact_terms,
    _doc_identifier_texts,
    _exact_term_regex,
    _is_exact_match,
    _joined_terms,
    _promote_exact_matches,
    _query_is_only_joined_terms,
    _tokenize_query,
)


@pytest.fixture
def feature_on(monkeypatch):
    monkeypatch.setattr(settings, "search_exact_term_first_enabled", True)


@pytest.fixture
def feature_off(monkeypatch):
    monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)


def _pattern(terms: list[str]) -> re.Pattern[str]:
    return re.compile(_exact_term_regex(terms), re.IGNORECASE)


# =============================================================================
# Helpers
# =============================================================================


@pytest.mark.unit
class TestJoinedTerms:
    """_joined_terms finds letters and digits joined by '-' or '.'."""

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("ABCASD-S1", ["abcasd-s1"]),
            ("where is ABCASD-S7 deployed.", ["abcasd-s7"]),
            ("v1.2-beta release", ["v1.2-beta"]),
            ("mcp.example.com.", ["mcp.example.com"]),
            ("A1-B2", ["a1-b2"]),
            ("ABCASD-S1 abcasd-s1", ["abcasd-s1"]),
            ("weather forecast", []),
            ("version 1.5", []),
            ("", []),
        ],
    )
    def test_extraction(self, query, expected):
        assert _joined_terms(query) == expected

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("my_tool-v2_", ["my_tool-v2"]),
            ("abc_-def", ["abc_-def"]),
            ("_abc-1_", ["abc-1"]),
            ("a--b c..d", []),
            ("x-y--z", ["x-y"]),
        ],
    )
    def test_underscores_and_repeated_joiners(self, query, expected):
        assert _joined_terms(query) == expected

    @pytest.mark.parametrize("payload", ["0" * 50000, "a-" * 25000, "a." * 25000 + "!"])
    def test_extraction_is_linear_time(self, payload):
        """CodeQL py/polynomial-redos: the old single-regex extraction took ~55 s on 50,000 zeros."""
        start = time.perf_counter()

        _joined_terms(payload)
        _query_is_only_joined_terms(payload)

        assert time.perf_counter() - start < 1.0

    def test_capped_at_max_terms(self):
        query = " ".join(f"term-{i}a" for i in range(MAX_JOINED_TERMS + 5))

        assert _joined_terms(query) == [f"term-{i}a" for i in range(MAX_JOINED_TERMS)]


@pytest.mark.unit
class TestTokenizerUnchanged:
    """_tokenize_query is deliberately untouched: its tokens drive scores and tool grading."""

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("ABCASD-S1", ["abcasd"]),
            ("real-time weather data", ["real", "time", "weather", "data"]),
            ("A1-B2", []),
            ("aws knowledge base", ["aws", "knowledge", "base"]),
        ],
    )
    def test_output_pinned(self, query, expected):
        assert _tokenize_query(query) == expected


@pytest.mark.unit
class TestExactTermRegex:
    """The exact-term regex matches whole terms only and escapes every term."""

    @pytest.mark.parametrize(
        "text",
        ["ABCASD-S1", "x ABCASD-S1.", "(abcasd-s1)", "/agents/abcasd-s1", "app=abcasd-s1;"],
    )
    def test_matches_whole_term(self, text):
        assert _pattern(["abcasd-s1"]).search(text)

    @pytest.mark.parametrize("text", ["ABCASD-S10", "XABCASD-S1", "abcasd-s1x", "abcasd s1"])
    def test_does_not_match_inside_a_longer_term(self, text):
        assert not _pattern(["abcasd-s1"]).search(text)

    def test_terms_are_escaped(self):
        regex = _exact_term_regex(["a.b-c"])

        assert re.escape("a.b-c") in regex
        assert not _pattern(["a.b-c"]).search("aXb-c")


@pytest.mark.unit
class TestIdentifierFields:
    """Only identifier fields count; prose fields never promote a result."""

    def test_reads_path_name_metadata_and_tags(self):
        doc = {"path": "/p", "name": "n", "metadata_text": "m", "tags": ["t1", 7, "t2"]}

        assert _doc_identifier_texts(doc) == ["/p", "n", "m", "t1", "t2"]

    def test_description_and_tools_do_not_count(self):
        doc = {
            "path": "/payments-gateway",
            "name": "payments-gateway",
            "description": "Front door for ABCASD-S1 traffic",
            "tools": [{"name": "abcasd-s1", "description": "ABCASD-S1"}],
        }

        assert not _is_exact_match(doc, _pattern(["abcasd-s1"]))

    def test_metadata_counts(self):
        doc = {"path": "/ledger-reader", "name": "ledger-reader", "metadata_text": "app_id XYZQ-K7"}

        assert _is_exact_match(doc, _pattern(["xyzq-k7"]))


@pytest.mark.unit
class TestPromoteExactMatches:
    """Promotion reorders only, keeps group order and non-increasing scores."""

    def test_exact_first_with_score_floor(self):
        a, b, c, d = ({"id": i} for i in "abcd")
        c["exact_match"] = True
        d["exact_match"] = True
        scored = [(a, 0.9), (b, 0.8), (c, 0.5), (d, 0.4)]

        result = _promote_exact_matches(scored)

        assert [doc["id"] for doc, _ in result] == ["c", "d", "a", "b"]
        assert [score for _, score in result] == [0.9, 0.9, 0.9, 0.8]

    def test_keeps_the_same_documents(self):
        docs = [{"id": i, "exact_match": i % 3 == 0} for i in range(9)]
        scored = [(doc, 1.0 - i / 10) for i, doc in enumerate(docs)]

        result = _promote_exact_matches(scored)

        assert sorted(doc["id"] for doc, _ in result) == list(range(9))

    def test_scores_stay_non_increasing(self):
        docs = [{"id": i, "exact_match": i in (2, 5, 7)} for i in range(8)]
        scored = [(doc, 1.0 - i / 10) for i, doc in enumerate(docs)]

        scores = [score for _, score in _promote_exact_matches(scored)]

        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize("flags", [[False, False], [True, True]])
    def test_unchanged_when_none_or_all_exact(self, flags):
        scored = [({"exact_match": flag}, 1.0 - i / 10) for i, flag in enumerate(flags)]

        assert _promote_exact_matches(scored) == scored


@pytest.mark.unit
class TestApplyExactTerms:
    """_apply_exact_terms keeps tokens and is off for plain queries or with the switch off."""

    def test_tokens_unchanged_with_joined_term(self, feature_on):
        tokens, pattern = _apply_exact_terms("ABCASD-S1", ["abcasd"])

        assert tokens == ["abcasd"]
        assert pattern is not None

    def test_short_parts_only_fall_back_to_joined_terms(self, feature_on):
        tokens, pattern = _apply_exact_terms("A1-B2", _tokenize_query("A1-B2"))

        assert tokens == ["a1-b2"]
        assert pattern.search("asset A1-B2")

    def test_plain_query_unchanged(self, feature_on):
        assert _apply_exact_terms("weather forecast", ["weather", "forecast"]) == (
            ["weather", "forecast"],
            None,
        )

    @pytest.mark.parametrize(
        "query",
        ["ABCASD-S1", "where is ABCASD-S7 deployed.", "XYZQ-K7", "issue-2102", "v1.2-beta notes"],
    )
    def test_identifier_with_digit_promotes_in_any_query(self, feature_on, query):
        _, pattern = _apply_exact_terms(query, _tokenize_query(query))

        assert pattern is not None

    @pytest.mark.parametrize("query", ["mcp-apps", "semantic-search", "mcp.example.com"])
    def test_query_of_only_joined_terms_promotes(self, feature_on, query):
        _, pattern = _apply_exact_terms(query, _tokenize_query(query))

        assert pattern is not None

    @pytest.mark.parametrize(
        "query",
        ["real-time weather data", "end-to-end testing tools", "connect to mcp.example.com"],
    )
    def test_hyphenated_word_in_a_sentence_does_not_promote(self, feature_on, query):
        """The A/B run caught this: metadata text can hold prose such as "real-time"."""
        assert _apply_exact_terms(query, _tokenize_query(query)) == (_tokenize_query(query), None)

    def test_only_digit_terms_used_in_a_mixed_query(self, feature_on):
        _, pattern = _apply_exact_terms("real-time ABCASD-S1", ["real", "time", "abcasd"])

        assert pattern.search("ABCASD-S1")
        assert not pattern.search("real-time")

    def test_switch_off_is_a_full_revert(self, feature_off):
        assert _apply_exact_terms("ABCASD-S1", ["abcasd"]) == (["abcasd"], None)
        assert _apply_exact_terms("A1-B2", []) == ([], None)


# =============================================================================
# Search paths
# =============================================================================


def _agent(
    name: str,
    embedding: list[float],
    description: str = "Payments service",
    metadata_text: str = "",
) -> dict:
    return {
        "_id": f"/{name}",
        "path": f"/{name}",
        "name": name,
        "description": description,
        "entity_type": "a2a_agent",
        "tags": [],
        "tools": [],
        "metadata_text": metadata_text,
        "is_enabled": True,
        "embedding": embedding,
    }


def _corpus() -> list[dict]:
    """abcasd-s1 is the closest vector to the query; abcasd-s12 is the one named."""
    docs = [_agent("abcasd-s1", [1.0, 0.0])]
    for i in range(2, 13):
        docs.append(_agent(f"abcasd-s{i}", [0.9, 0.1 * i]))
    docs.append(_agent("payments-gateway", [0.99, 0.01], description="Front door for ABCASD-S12"))
    docs.append(_agent("ledger-reader", [0.0, 1.0], metadata_text="app_id XYZQ-K7"))
    return docs


def _cursor(items: list[dict]) -> MagicMock:
    cursor = MagicMock()
    cursor.limit = MagicMock(return_value=cursor)

    async def to_list(length=None):
        return [dict(item) for item in items]

    cursor.to_list = to_list
    return cursor


def _client_side_repo(docs: list[dict]) -> DocumentDBSearchRepository:
    repo = DocumentDBSearchRepository.__new__(DocumentDBSearchRepository)
    collection = MagicMock()
    collection.find = MagicMock(side_effect=lambda *a, **k: _cursor(docs))
    repo._get_collection = AsyncMock(return_value=collection)
    return repo


async def _client_side_paths(query: str) -> list[str]:
    """Every result, so ordering can be compared without the top-N cut."""
    repo = _client_side_repo(_corpus())
    result = await repo._client_side_search(query, [1.0, 0.0], ["a2a_agent"], 50)
    return [agent["path"] for agent in result["agents"]]


@pytest.mark.unit
@pytest.mark.asyncio
class TestClientSidePath:
    """MongoDB CE path: Python scoring over every document."""

    async def test_named_asset_ranks_first(self, feature_on):
        paths = await _client_side_paths("ABCASD-S12")

        assert paths[0] == "/abcasd-s12"

    async def test_switch_off_restores_previous_order(self, feature_on, monkeypatch):
        on = await _client_side_paths("ABCASD-S12")
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await _client_side_paths("ABCASD-S12")

        assert off[0] != "/abcasd-s12"
        assert sorted(on) == sorted(off)

    async def test_other_results_keep_scores_and_order(self, feature_on, monkeypatch):
        """Results that are not exact matches keep their exact scores and order."""
        repo = _client_side_repo(_corpus())
        on = await repo._client_side_search("ABCASD-S12", [1.0, 0.0], ["a2a_agent"], 50)
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await repo._client_side_search("ABCASD-S12", [1.0, 0.0], ["a2a_agent"], 50)

        def others(result):
            return [
                (a["path"], a["relevance_score"])
                for a in result["agents"]
                if a["path"] != "/abcasd-s12"
            ]

        assert others(on) == others(off)

    async def test_only_the_exact_match_moves(self, feature_on, monkeypatch):
        on = await _client_side_paths("ABCASD-S12")
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await _client_side_paths("ABCASD-S12")

        assert on == ["/abcasd-s12"] + [path for path in off if path != "/abcasd-s12"]

    async def test_description_only_mention_is_not_promoted(self, feature_on, monkeypatch):
        on = await _client_side_paths("ABCASD-S12")
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await _client_side_paths("ABCASD-S12")

        on_rest = [path for path in on if path != "/abcasd-s12"]
        off_rest = [path for path in off if path != "/abcasd-s12"]
        assert on_rest.index("/payments-gateway") == off_rest.index("/payments-gateway")

    async def test_plain_query_identical_with_switch_on_and_off(self, feature_on, monkeypatch):
        on = await _client_side_paths("payments service")
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await _client_side_paths("payments service")

        assert on == off

    async def test_metadata_identifier_found_first(self, feature_on):
        paths = await _client_side_paths("XYZQ-K7")

        assert paths[0] == "/ledger-reader"

    async def test_log_line_has_counts_not_terms(self, feature_on, caplog):
        caplog.set_level(logging.INFO)

        await _client_side_paths("ABCASD-S12")

        lines = [r.getMessage() for r in caplog.records if "joined query term" in r.getMessage()]
        assert lines
        assert all("abcasd" not in line.lower() for line in lines)


def _capturing_repo(embedding: list[float] | None) -> DocumentDBSearchRepository:
    """A repo whose collection records every aggregate and find, returning no documents."""
    repo = DocumentDBSearchRepository.__new__(DocumentDBSearchRepository)
    repo._pipelines = []
    repo._finds = []
    collection = MagicMock()

    def aggregate(pipeline, *a, **k):
        repo._pipelines.append(pipeline)
        return _cursor([])

    def find(filter_query=None, *a, **k):
        repo._finds.append(filter_query or {})
        return _cursor([])

    collection.aggregate = MagicMock(side_effect=aggregate)
    collection.find = MagicMock(side_effect=find)
    repo._get_collection = AsyncMock(return_value=collection)
    repo._embed_texts = AsyncMock(return_value=[embedding] if embedding else [])
    repo._default_search_scope = AsyncMock(return_value=["a2a_agent"])
    repo._cached_doc_count = AsyncMock(return_value=100)
    return repo


def _has_exact_stage(pipeline: list[dict]) -> bool:
    return any("exact_match" in stage.get("$addFields", {}) for stage in pipeline)


def _is_exact_find(filter_query: dict) -> bool:
    return "$and" in filter_query


def _hybrid_repo(vector_docs: list[dict], keyword_docs: list[dict], exact_docs: list[dict]):
    """A repo for the DocumentDB path: aggregate returns the vector candidates in
    rank order; find returns the keyword candidates, or the exact-match ones for
    the $and filter of the exact query."""
    repo = _capturing_repo([1.0, 0.0])
    collection = MagicMock()

    def aggregate(pipeline, *a, **k):
        repo._pipelines.append(pipeline)
        return _cursor(vector_docs)

    def find(filter_query=None, *a, **k):
        filter_query = filter_query or {}
        repo._finds.append(filter_query)
        return _cursor(exact_docs if _is_exact_find(filter_query) else keyword_docs)

    collection.aggregate = MagicMock(side_effect=aggregate)
    collection.find = MagicMock(side_effect=find)
    repo._get_collection = AsyncMock(return_value=collection)
    return repo


def _vector_docs() -> list[dict]:
    """Vector candidates as the pipeline returns them (boost stage applied), best first."""
    docs = []
    for i in (1, 2, 3, 4, 5, 6):
        doc = _agent(f"abcasd-s{i}", [1.0, 0.1 * i])
        doc["text_boost"] = 8.0
        docs.append(doc)
    return docs


def _named_doc() -> dict:
    return _agent("abcasd-s12", [0.5, 0.5])


@pytest.mark.unit
@pytest.mark.asyncio
class TestHybridPath:
    """DocumentDB path: keyword query unchanged; exact matches come from a separate query."""

    async def test_joined_term_adds_a_separate_exact_query(self, feature_on):
        repo = _capturing_repo([0.1, 0.2])

        await repo.search("ABCASD-S1", ["a2a_agent"], 10)

        exact = [f for f in repo._finds if _is_exact_find(f)]
        keyword = [f for f in repo._finds if not _is_exact_find(f)]
        assert len(exact) == 1 and len(keyword) == 1
        assert not any(_has_exact_stage(p) for p in repo._pipelines)

    async def test_exact_query_applies_the_status_filter(self, feature_on):
        repo = _capturing_repo([0.1, 0.2])

        await repo.search("ABCASD-S1", ["a2a_agent"], 10)

        (exact,) = [f for f in repo._finds if _is_exact_find(f)]
        assert any("is_enabled" in str(c) or "status" in str(c) for c in exact["$and"])

    async def test_plain_query_keeps_one_find_and_no_exact_stage(self, feature_on):
        repo = _capturing_repo([0.1, 0.2])

        await repo.search("payments service", ["a2a_agent"], 10)

        assert len(repo._finds) == 1
        assert not any(_has_exact_stage(p) for p in repo._pipelines)

    async def test_switch_off_keeps_one_find_and_no_exact_stage(self, feature_off):
        repo = _capturing_repo([0.1, 0.2])

        await repo.search("ABCASD-S1", ["a2a_agent"], 10)

        assert len(repo._finds) == 1
        assert not any(_has_exact_stage(p) for p in repo._pipelines)

    async def test_exact_only_doc_ranks_first(self, feature_on):
        repo = _hybrid_repo(_vector_docs(), [], [_named_doc()])

        result = await repo.search("ABCASD-S12", ["a2a_agent"], 50)

        assert result["agents"][0]["path"] == "/abcasd-s12"

    async def test_other_results_keep_order_and_scores(self, feature_on, monkeypatch):
        """The fix for the ECS finding: other candidates are untouched by the exact query."""
        on = await _hybrid_repo(_vector_docs(), [], [_named_doc()]).search(
            "ABCASD-S12", ["a2a_agent"], 50
        )
        monkeypatch.setattr(settings, "search_exact_term_first_enabled", False)
        off = await _hybrid_repo(_vector_docs(), [], [_named_doc()]).search(
            "ABCASD-S12", ["a2a_agent"], 50
        )

        def others(result):
            return [
                (a["path"], a["relevance_score"])
                for a in result["agents"]
                if a["path"] != "/abcasd-s12"
            ]

        assert others(on) == others(off)
        assert "/abcasd-s12" not in [a["path"] for a in off["agents"]]


@pytest.mark.unit
@pytest.mark.asyncio
class TestLexicalOnlyPath:
    """No-embedding path: exact matches sorted first before the limit."""

    async def test_joined_term_sorts_exact_first(self, feature_on):
        repo = _capturing_repo(None)

        await repo.search("ABCASD-S1", ["a2a_agent"], 10)

        pipeline = repo._pipelines[-1]
        assert _has_exact_stage(pipeline)
        assert {"$sort": {"exact_match": -1, "text_boost": -1}} in pipeline

    async def test_plain_query_pipeline_unchanged(self, feature_on):
        repo = _capturing_repo(None)

        await repo.search("payments service", ["a2a_agent"], 10)

        pipeline = repo._pipelines[-1]
        assert not _has_exact_stage(pipeline)
        assert {"$sort": {"text_boost": -1}} in pipeline

    async def test_short_parts_only_query_now_searches(self, feature_on):
        repo = _capturing_repo(None)

        await repo.search("A1-B2", ["a2a_agent"], 10)

        assert repo._pipelines, "A1-B2 used to return before querying"
