"""DocumentDB-based repository for hybrid search (text + vector)."""

import asyncio
import json
import logging
import math
import re
import time
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection
from pymongo import ReplaceOne

from ...core.config import embedding_config, settings
from ...core.mcp_apps import (
    model_visible_tools,
    stored_ui_resource_uri,
)
from ...schemas.agent_models import AgentCard
from ...utils.embedding_text import EmbeddingText
from ...utils.embeddings_provider import default_retry_max_input_chars
from ...utils.metadata import flatten_metadata_to_text
from ...utils.tool_annotations import stored_tool_annotations
from ...utils.vector import cosine_similarity
from ..interfaces import SearchRepositoryBase
from .client import get_collection_name, get_documentdb_client
from .tool_search import (
    TOOL_ENTITY_TYPE,
    build_tool_documents,
    format_tool_result,
    tool_collection_name,
    tool_keyword_score,
)

logger = logging.getLogger(__name__)


# Stopwords to filter out when tokenizing queries for keyword matching
_STOPWORDS: set[str] = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "can",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "about",
    "as",
    "into",
    "through",
    "from",
    "what",
    "when",
    "where",
    "who",
    "which",
    "how",
    "why",
    "get",
    "set",
    "put",
}


# Reported for a path whose entry was stored without a vector. The entry is still
# found by keyword search; the registry log has the provider's error for the path.
REINDEX_NO_EMBEDDING_ERROR: str = (
    "Stored without an embedding: the embeddings provider rejected or failed the "
    "request. The entry is still found by keyword search; see the registry log for "
    "the provider's error."
)


# Matches an embeddings-collection record that actually has a vector. A record whose
# embedding call failed is stored with an empty list (still found by keyword search),
# so the record existing is not enough. $nin with None also excludes a missing field.
HAS_VECTOR_FILTER: dict[str, Any] = {"embedding": {"$nin": [None, []]}}

# How long to wait before checking again whether every server has tool documents.
TOOL_DOCUMENTS_RECHECK_SECONDS: float = 30.0


def _reindex_detail(
    path: str,
    entity_type: str,
    embedded: bool,
) -> dict[str, Any]:
    """Build one reindex result, failing a path that was stored without a vector."""
    if embedded:
        return {"path": path, "entity_type": entity_type, "status": "success"}
    return {
        "path": path,
        "entity_type": entity_type,
        "status": "failed",
        "error": REINDEX_NO_EMBEDDING_ERROR,
    }


def _tokenize_query(query: str) -> list[str]:
    """Tokenize a query string into meaningful keywords.

    Splits on non-word characters, filters stopwords and short tokens.

    Args:
        query: The search query string

    Returns:
        List of lowercase tokens suitable for keyword matching
    """
    tokens = [
        token.lower()
        for token in re.split(r"\W+", query)
        if token and len(token) > 2 and token.lower() not in _STOPWORDS
    ]
    return tokens


def _tokens_match_text(
    tokens: list[str],
    text: str,
) -> bool:
    """Check if any token matches within the given text.

    Args:
        tokens: List of query tokens
        text: Text to search within

    Returns:
        True if any token is found in the text
    """
    if not tokens or not text:
        return False
    text_lower = text.lower()
    return any(token in text_lower for token in tokens)


# Joined terms (issue #2184): letters and digits joined by "-" or ".", such as
# "abcasd-s1" or "v1.2-beta". A result holding one as a whole word in an
# identifier field is listed first. _tokenize_query() is deliberately left as it
# is, because its tokens also drive keyword scores and tool grading.
# Extraction runs in linear time on the user's query: the query is split on
# characters that cannot be part of a term, then on repeated joiners. A single
# pattern with nested repetition here is a polynomial-backtracking (ReDoS) risk.
_NON_TERM_CHARS: re.Pattern[str] = re.compile(r"[^a-z0-9_.\-]+")
_REPEATED_JOINERS: re.Pattern[str] = re.compile(r"[-.]{2,}")

# At most this many joined terms are used per query, which also bounds the size
# of the exact-match regex sent to the database.
MAX_JOINED_TERMS: int = 10


def _term_candidates(
    query: str,
) -> list[str]:
    """Split the lowercased query into the pieces a joined term can be.

    Pieces are runs of letters, digits, "_", "-" and ".", cut at any repeated
    "-" or "." and stripped of those characters at both ends. Linear time.

    Example:
        >>> _term_candidates("Where is ABCASD-S1 deployed.")
        ['where', 'is', 'abcasd-s1', 'deployed']
    """
    candidates: list[str] = []
    for chunk in _NON_TERM_CHARS.split(query.lower()):
        for piece in _REPEATED_JOINERS.split(chunk):
            piece = piece.strip("._-")
            if piece:
                candidates.append(piece)
    return candidates


def _is_joined(
    candidate: str,
) -> bool:
    """True for a candidate that joins two or more parts with "-" or "."."""
    return "-" in candidate or "." in candidate


def _joined_terms(
    query: str,
) -> list[str]:
    """Return the query's joined terms, lowercased and without duplicates.

    A joined term must contain a letter, so a decimal such as "1.5" is not one.
    Leading and trailing "." and "_" are stripped, so a term at the end of a
    sentence ("ABCASD-S1.") still counts. Order follows the query.

    Args:
        query: The search query string.

    Returns:
        Up to MAX_JOINED_TERMS terms, for example ["abcasd-s1"].

    Example:
        >>> _joined_terms("Where is ABCASD-S1 deployed.")
        ['abcasd-s1']
    """
    found: list[str] = []
    for candidate in _term_candidates(query):
        if not _is_joined(candidate):
            continue
        if any(char.isalpha() for char in candidate) and candidate not in found:
            found.append(candidate)
        if len(found) == MAX_JOINED_TERMS:
            break
    return found


def _query_is_only_joined_terms(
    query: str,
) -> bool:
    """True when nothing but joined terms remains in the query (for example "mcp-apps")."""
    candidates = _term_candidates(query)
    return bool(candidates) and all(_is_joined(candidate) for candidate in candidates)


def _exact_terms_for_search(
    query: str,
) -> list[str]:
    """Return the joined terms to rank first, or [] when none applies.

    Only identifier-like terms are used. Terms that contain a digit
    ("abcasd-s1", "issue-2102", "v1.2-beta") are used, and only those when
    there are any. Without one, all joined terms are used when the query is
    nothing but joined terms ("mcp-apps"). A hyphenated word inside an ordinary
    sentence ("real-time weather data") is not used, because metadata text can
    hold prose and such a word would reorder an ordinary query.

    Every new ranking branch is behind a non-empty result here, so with
    SEARCH_EXACT_TERM_FIRST_ENABLED=false search runs exactly as before.
    """
    if not settings.search_exact_term_first_enabled:
        return []
    terms = _joined_terms(query)
    # An identifier with a digit wins: "real-time ABCASD-S1" promotes only abcasd-s1.
    digit_terms = [term for term in terms if any(char.isdigit() for char in term)]
    if digit_terms:
        return digit_terms
    if terms and _query_is_only_joined_terms(query):
        return terms
    return []


def _exact_term_regex(
    terms: list[str],
) -> str:
    """Build the whole-word regex for joined terms; every term is re.escape'd.

    A term must not sit inside a longer word: "abcasd-s1" does not match
    "abcasd-s10" or "xabcasd-s1". Written without lookarounds so every
    supported database's regex engine accepts it. Use with case-insensitive
    matching.
    """
    alternation = "|".join(re.escape(term) for term in terms)
    return f"(^|[^a-zA-Z0-9])({alternation})([^a-zA-Z0-9]|$)"


def _doc_identifier_texts(
    doc: dict[str, Any],
) -> list[str]:
    """Return the identifier fields a joined term is looked for in.

    Keep in step with _build_exact_match_stage(), which reads the same fields
    in the database. Description and tools are excluded on purpose: they hold
    prose, where hyphenated words such as "real-time" are common.
    """
    texts = [doc.get("path") or "", doc.get("name") or "", doc.get("metadata_text") or ""]
    for tag in doc.get("tags") or []:
        if isinstance(tag, str):
            texts.append(tag)
    return texts


def _is_exact_match(
    doc: dict[str, Any],
    exact_pattern: re.Pattern[str],
) -> bool:
    """True when an identifier field of the document holds a joined term as a whole word."""
    return any(text and exact_pattern.search(text) for text in _doc_identifier_texts(doc))


def _apply_exact_terms(
    query: str,
    query_tokens: list[str],
) -> tuple[list[str], re.Pattern[str] | None]:
    """Return the tokens to search with and the exact-term pattern.

    The tokens are returned unchanged, except when they are empty and the query
    has joined terms (for example "A1-B2", whose parts are too short to keep):
    then the joined terms become the tokens. Such a query found nothing before.

    Args:
        query: The search query string.
        query_tokens: Output of _tokenize_query(query).

    Returns:
        (tokens, pattern). pattern is None when there is no joined term or the
        feature is off, and every exact-match branch is skipped.
    """
    exact_terms = _exact_terms_for_search(query)
    if not exact_terms:
        return query_tokens, None
    tokens = query_tokens or list(exact_terms)
    return tokens, re.compile(_exact_term_regex(exact_terms), re.IGNORECASE)


def _log_exact_promotion(
    search_path: str,
    scored_results: list[tuple[dict, float]],
) -> None:
    """Log how many exact matches were listed first. Counts only: never the query or terms."""
    promoted = sum(1 for doc, _ in scored_results if doc.get("exact_match"))
    logger.info(
        "%s search: %d of %d results hold a joined query term and are listed first",
        search_path,
        promoted,
        len(scored_results),
    )


def _promote_exact_matches(
    scored_results: list[tuple[dict, float]],
) -> list[tuple[dict, float]]:
    """List exact matches first, keeping each group's order and non-increasing scores.

    Only reorders: the same documents come back. An exact match scoring below
    the best other result is raised to that score, so the list stays sorted by
    score and score normalization still maps the top result to 1.0.

    Args:
        scored_results: (doc, score) tuples sorted best first; a doc's
            "exact_match" key marks an exact match.

    Returns:
        The reordered list, or the input unchanged when it has no exact match
        or only exact matches.
    """
    exact = [(doc, score) for doc, score in scored_results if doc.get("exact_match")]
    others = [(doc, score) for doc, score in scored_results if not doc.get("exact_match")]
    if not exact or not others:
        return scored_results
    floor = others[0][1]
    promoted = [(doc, max(score, floor)) for doc, score in exact]
    return promoted + others


# Maximum possible text_boost sum for lexical scoring normalization
# path(5.0) + name(3.0) + description(2.0) + tag(1.5) + metadata(1.0) + tool(1.0) = 13.5
MAX_LEXICAL_BOOST: float = 13.5

# RRF sensitivity constant (industry standard: k=60)
# Higher k smooths differences between ranks; lower k amplifies top positions.
RRF_K: int = 60

# Maximum fraction of max_results any single entity type can claim
# when other entity types have results competing for slots.
# 0.6 means no type gets more than 60% of total unless no competition.
SOFT_CAP_RATIO: float = 0.6


def _tool_extraction_limit(
    max_results: int,
) -> int:
    """Calculate the maximum number of tools to extract from server matching_tools.

    Uses the soft cap ratio but never goes below 3 for backward compatibility.

    Args:
        max_results: The max_results parameter from the search request.

    Returns:
        Maximum number of tools to extract.
    """
    return max(3, math.ceil(max_results * SOFT_CAP_RATIO))


def _format_custom_result(
    doc: dict[str, Any],
    relevance_score: float,
) -> dict[str, Any]:
    """Format a custom-entity search hit into a generic result envelope.

    Custom types have no fixed schema, so the result carries the entity_type
    discriminator and the common envelope fields; the schema-driven UI renders
    attributes from the type descriptor.
    """
    return {
        "entity_type": doc.get("entity_type"),
        "path": doc.get("path"),
        "name": doc.get("name"),
        "description": doc.get("description"),
        "tags": doc.get("tags", []),
        "visibility": doc.get("visibility", "private"),
        "owner": doc.get("owner"),
        "allowed_groups": doc.get("allowed_groups", []),
        "is_enabled": doc.get("is_enabled", False),
        "relevance_score": relevance_score,
        "match_context": doc.get("description"),
    }


def _format_skill_result(
    doc: dict[str, Any],
    relevance_score: float,
) -> dict[str, Any]:
    """Format a skill search hit into its result entry.

    Shared by every search path (vector, client-side, lexical) so the skill
    fields cannot drift between them. Health is deliberately absent: the
    search route reads it from the skills collection, the single store a
    health check writes to (issue #1952).

    Args:
        doc: Search-index document for the skill.
        relevance_score: Score assigned by the calling search path.

    Returns:
        Skill result entry consumed by the semantic search route and by ARD
        search, which publishes ``updated_at`` as the catalog entry's
        last-modified time without a per-hit database read.
    """
    metadata = doc.get("metadata") or {}
    return {
        "entity_type": "skill",
        "path": doc.get("path"),
        "skill_name": doc.get("name"),
        "description": doc.get("description"),
        "tags": doc.get("tags", []),
        "skill_md_url": metadata.get("skill_md_url"),
        "skill_md_raw_url": metadata.get("skill_md_raw_url"),
        "version": metadata.get("version"),
        "author": metadata.get("author"),
        "visibility": doc.get("visibility", "public"),
        "allowed_groups": doc.get("allowed_groups", []),
        "owner": doc.get("owner"),
        "is_enabled": doc.get("is_enabled", False),
        "status": doc.get("status", "active"),
        "relevance_score": relevance_score,
        "match_context": doc.get("description"),
        "updated_at": doc.get("indexed_at"),
    }


def _distribute_results(
    scored_results: list[tuple[dict, float]],
    max_results: int,
) -> list[tuple[dict, float]]:
    """Select top results with competitive soft caps per entity type.

    Picks the top max_results items by relevance_score. A soft cap prevents
    any single entity type from taking more than 60% of slots -- but the cap
    is only enforced when other entity types have results waiting below in
    the ranking. If no other types remain, the cap is lifted.

    Uses a two-pass approach:
    1. First pass: pick items respecting soft caps
    2. Backfill pass: if we haven't reached max_results, fill remaining
       slots from skipped items (highest score first)

    Args:
        scored_results: List of (doc, relevance_score) tuples, sorted by
            relevance_score descending.
        max_results: Maximum number of results to return.

    Returns:
        Filtered list of (doc, relevance_score) tuples, length <= max_results.
    """
    if not scored_results or max_results <= 0:
        return []

    soft_cap = max(1, math.ceil(max_results * SOFT_CAP_RATIO))
    type_counts: dict[str, int] = {}
    selected: list[tuple[dict, float]] = []
    skipped: list[tuple[dict, float]] = []

    # Pre-compute which entity types exist at each position onward.
    # remaining_types[i] = set of entity types present in scored_results[i:]
    total = len(scored_results)
    remaining_types: list[set[str]] = [set() for _ in range(total + 1)]
    for i in range(total - 1, -1, -1):
        entity_type = scored_results[i][0].get("entity_type", "")
        remaining_types[i] = remaining_types[i + 1] | {entity_type}

    # Pass 1: pick items respecting soft caps
    for i, (doc, score) in enumerate(scored_results):
        if len(selected) >= max_results:
            break

        entity_type = doc.get("entity_type", "")
        current_count = type_counts.get(entity_type, 0)

        if current_count >= soft_cap:
            # Check if other types still have results after this position
            types_after = remaining_types[i + 1] - {entity_type}
            if types_after:
                skipped.append((doc, score))
                continue  # Other types waiting -- enforce cap
            # No competition -- allow this type to fill remaining slots

        selected.append((doc, score))
        type_counts[entity_type] = current_count + 1

    # Pass 2: backfill from skipped items if we haven't reached max_results
    # Skipped items are already in descending score order
    for doc, score in skipped:
        if len(selected) >= max_results:
            break
        selected.append((doc, score))

    logger.debug(
        "Search distribution: max_results=%d, soft_cap=%d, selected=%d, per_type=%s",
        max_results,
        soft_cap,
        len(selected),
        dict(type_counts),
    )

    return selected


def _reciprocal_rank_fusion(
    vector_ranked: list[dict],
    keyword_ranked: list[dict],
    k: int = RRF_K,
) -> list[tuple[dict, float]]:
    """Combine vector and keyword ranked lists using Reciprocal Rank Fusion.

    RRF produces a single merged ranking from two independently-ranked lists
    without needing score normalization. The formula per document is:

        rrf_score = sum over lists: 1 / (k + rank)

    where rank starts at 1 for the top result in each list.

    This is the industry standard approach used by Elasticsearch, OpenSearch,
    MongoDB Atlas, and Azure AI Search (all with k=60).

    Args:
        vector_ranked: Documents sorted by vector similarity (best first).
            Documents missing from this list (no embedding) simply receive
            no vector contribution.
        keyword_ranked: Documents sorted by text_boost (best first).
        k: Sensitivity constant. Default 60 (industry standard).
            Higher k reduces the influence of top positions.

    Returns:
        List of (doc, rrf_score) tuples sorted by rrf_score descending.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for rank_zero, doc in enumerate(vector_ranked):
        doc_id = doc.get("_id") or doc.get("path", f"__vec_{rank_zero}")
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_zero + 1)
        doc_map[doc_id] = doc

    for rank_zero, doc in enumerate(keyword_ranked):
        doc_id = doc.get("_id") or doc.get("path", f"__kw_{rank_zero}")
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_zero + 1)
        doc_map[doc_id] = doc

    results = [(doc_map[doc_id], score) for doc_id, score in scores.items()]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


SCORE_DISPLAY_FLOOR: float = 0.10

# model.encode() is CPU-bound and runs in a worker thread (issue #1751). The
# thread keeps the event loop free, but unbounded threads would let N concurrent
# searches run N torch encodes over the same cores and make every one slower, so
# admission is capped. Torch also parallelises inside a single encode, which is
# why the cap is small rather than the executor default of min(32, cpu_count+4).
_ENCODE_CONCURRENCY: int = max(1, settings.embeddings_encode_concurrency)
_encode_semaphore: asyncio.Semaphore | None = None


def _get_encode_semaphore() -> asyncio.Semaphore:
    """Lazily build the encode semaphore on the running loop.

    Built on first use rather than at import so it binds to the loop that
    actually serves requests.

    Returns:
        The process-wide semaphore gating concurrent model.encode() calls.
    """
    global _encode_semaphore
    if _encode_semaphore is None:
        _encode_semaphore = asyncio.Semaphore(_ENCODE_CONCURRENCY)
    return _encode_semaphore


def _attach_similarity_scores(
    grouped_results: dict[str, list[dict[str, Any]]],
    selected_results: list[tuple[dict, float]],
    query_embedding: list[float] | None,
) -> None:
    """Stamp each hit with its raw cosine similarity to the query, in place.

    ``relevance_score`` is a ranking signal: under RRF it is rank-relative,
    and ``_normalize_scores`` maps the best hit to exactly 1.0 whatever its
    real similarity. Callers that need an absolute "how alike are these"
    number, rather than "what came first", read ``similarity_score``.

    Hits are matched to their source document by ``path``, which the search
    collection also uses as ``_id``, so it is unique across entity types.
    Tool entries lifted out of a parent server carry ``server_path`` rather
    than ``path`` and are left untouched, as are all entries when the query
    could not be embedded.
    """
    if not query_embedding:
        return

    similarity_by_path: dict[str, float] = {}
    for doc, _ in selected_results:
        path = doc.get("path")
        if path:
            similarity_by_path[str(path)] = cosine_similarity(
                query_embedding, doc.get("embedding") or []
            )

    for entries in grouped_results.values():
        for entry in entries:
            path = entry.get("path")
            if path is not None and str(path) in similarity_by_path:
                entry["similarity_score"] = similarity_by_path[str(path)]


def _normalize_scores(
    scored_results: list[tuple[dict, float]],
    max_results: int = 10,
) -> list[tuple[dict, float]]:
    """Normalize scores to [0, 1] and drop results below the display floor.

    Maps the highest score to 1.0 and scales others proportionally.
    Results whose normalized score falls below SCORE_DISPLAY_FLOOR (10%)
    are excluded, unless that would leave fewer results than max_results.

    For a single result, returns 1.0. For empty input, returns empty.

    Args:
        scored_results: List of (doc, score) tuples (any score range).
        max_results: Don't drop results if we'd have fewer than this.

    Returns:
        Filtered list with scores in [0, 1.0].
    """
    if not scored_results:
        return []
    if len(scored_results) == 1:
        return [(scored_results[0][0], 1.0)]

    max_score = scored_results[0][1]
    min_score = scored_results[-1][1]

    if max_score == min_score:
        return [(doc, 1.0) for doc, _ in scored_results]

    normalized = []
    for doc, score in scored_results:
        norm = (score - min_score) / (max_score - min_score)
        display_score = max(0.0, round(norm, 4))
        normalized.append((doc, display_score))

    above_floor = [item for item in normalized if item[1] >= SCORE_DISPLAY_FLOOR]

    if len(above_floor) >= max_results:
        return above_floor

    return normalized


def _searches_tool_documents(
    entity_types: list[str] | None,
) -> bool:
    """Return True if a search should rank tools from their own documents.

    An unscoped search returns tools today, so it searches tool documents too. A
    search scoped to other types (only servers, say) keeps lifting tools out of
    server hits, as before.
    """
    if not settings.search_tool_documents_enabled:
        return False
    return entity_types is None or TOOL_ENTITY_TYPE in entity_types


def _is_same_embedding_model(
    stored: dict[str, Any] | None,
    current: dict[str, Any],
) -> bool:
    """Return True if a stored vector was made by the current embedding model.

    Two models can share a vector size, and so a collection, but their vectors
    cannot be compared with each other.
    """
    stored = stored or {}
    return all(stored.get(key) == current.get(key) for key in ("provider", "model"))


def _rank_tool_documents(
    documents: list[dict[str, Any]],
    query_embedding: list[float],
    query_tokens: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    """Rank tool documents by their own vector and keyword scores.

    Each tool is scored against the query directly, the same way servers are:
    cosine similarity of its vector, and keyword overlap with its name,
    description and server. The two rankings are fused with the configured
    method, then the best ``limit`` tools are returned as search results.

    Args:
        documents: Candidate tool documents.
        query_embedding: The query's vector.
        query_tokens: Tokenized query.
        limit: How many tools to return.

    Returns:
        Tool results, best first, shaped like tools lifted from a server hit.
    """
    similarity: dict[str, float] = {}
    vector_scored: list[tuple[dict, float]] = []
    keyword_scored: list[tuple[dict, float]] = []
    for doc in documents:
        embedding = doc.get("embedding")
        if embedding:
            score = cosine_similarity(query_embedding, embedding)
            similarity[doc["_id"]] = score
            vector_scored.append((doc, score))
        keyword = tool_keyword_score(doc, query_tokens)
        doc["text_boost"] = keyword
        if keyword > 0:
            keyword_scored.append((doc, keyword))

    # Many tools share a keyword score, and rank fusion turns the order of ties into
    # a score. Break them by similarity, then id, not by the order tools were stored.
    vector_scored.sort(key=lambda item: (-item[1], item[0]["_id"]))
    keyword_scored.sort(
        key=lambda item: (-item[1], -similarity.get(item[0]["_id"], -1.0), item[0]["_id"])
    )

    if settings.search_fusion_method == "rrf":
        fused = _reciprocal_rank_fusion(
            [doc for doc, _ in vector_scored],
            [doc for doc, _ in keyword_scored],
        )
        ranked = _normalize_scores(fused, limit)
    else:
        scores: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for doc, vector_score in vector_scored:
            scores[doc["_id"]] = (vector_score + 1.0) / 2.0 + doc["text_boost"] * 0.1
            by_id[doc["_id"]] = doc
        for doc, keyword in keyword_scored:
            if doc["_id"] not in scores:
                scores[doc["_id"]] = keyword * 0.1
                by_id[doc["_id"]] = doc
        ranked = sorted(
            ((by_id[doc_id], min(1.0, max(0.0, score))) for doc_id, score in scores.items()),
            key=lambda item: item[1],
            reverse=True,
        )

    return [
        format_tool_result(doc, score, similarity.get(doc["_id"])) for doc, score in ranked[:limit]
    ]


def _score_tool_relevance(
    tool_name: str,
    tool_description: str,
    query_tokens: list[str],
) -> float:
    """Score a tool independently based on keyword match strength.

    Returns a score between 0.0 and 1.0 based on how well the tool's
    name and description match the query tokens.

    Args:
        tool_name: The tool's name
        tool_description: The tool's description
        query_tokens: Tokenized query

    Returns:
        Score from 0.0 to 1.0
    """
    if not query_tokens:
        return 0.0

    score = 0.0
    name_lower = tool_name.lower()
    desc_lower = tool_description.lower()

    matched_tokens = 0
    for token in query_tokens:
        if token in name_lower:
            score += 0.5
            matched_tokens += 1
        elif token in desc_lower:
            score += 0.3
            matched_tokens += 1

    if not matched_tokens:
        return 0.0

    token_coverage = matched_tokens / len(query_tokens)
    score = min(1.0, score) * 0.7 + token_coverage * 0.3

    return round(min(1.0, score), 4)


def _mcp_app_hash_suffix(
    tools: list[dict[str, Any]],
) -> str:
    """Return the MCP Apps page addresses as text to add to a content hash.

    Empty when no tool has a page, so a server without an MCP App keeps the
    hash it had before page addresses were indexed and is not re-embedded.

    Args:
        tools: The tools that will be indexed for the server.

    Returns:
        "" or a line listing "name=ui://..." pairs in sorted order.
    """
    pairs: list[str] = []
    for tool in tools:
        uri = stored_ui_resource_uri(tool)
        if uri:
            pairs.append(f"{tool.get('name', '')}={uri}")
    if not pairs:
        return ""
    return "\nmcp-apps:" + ",".join(sorted(pairs))


def _attach_ui_resource_uris(
    matching_tools: list[dict[str, Any]],
    indexed_tools: list[dict[str, Any]],
) -> None:
    """Copy each indexed tool's MCP Apps page address onto its matching entry.

    The search pipelines build matching_tools from name and description only.
    An agent that finds a tool also needs to know whether it opens an MCP App
    page, so the address is added here, in place, when the indexed tool has one.

    Args:
        matching_tools: Matching tool entries, each with a tool_name.
        indexed_tools: The server document's indexed tools.
    """
    uri_by_name: dict[str, str] = {}
    for tool in indexed_tools or []:
        uri = tool.get("ui_resource_uri")
        if uri:
            uri_by_name[tool.get("name", "")] = uri
    if not uri_by_name:
        return
    for tool in matching_tools or []:
        uri = uri_by_name.get(tool.get("tool_name", ""))
        if uri:
            tool["ui_resource_uri"] = uri


def _annotation_hash_suffix(
    tools: list[dict[str, Any]],
) -> str:
    """Return the tools' MCP annotations as text to add to a content hash.

    Empty when no tool has annotations, so a server without them keeps the hash
    it had before annotations were indexed and is not re-embedded.

    Args:
        tools: The tools that will be indexed for the server.

    Returns:
        "" or a line listing "name=<canonical JSON>" pairs in sorted order.
    """
    pairs: list[str] = []
    for tool in tools:
        annotations = stored_tool_annotations(tool)
        if annotations:
            canonical = json.dumps(annotations, sort_keys=True, separators=(",", ":"))
            pairs.append(f"{tool.get('name', '')}={canonical}")
    if not pairs:
        return ""
    return "\nannotations:" + ",".join(sorted(pairs))


def _attach_tool_annotations(
    matching_tools: list[dict[str, Any]],
    indexed_tools: list[dict[str, Any]],
) -> None:
    """Copy each indexed tool's MCP annotations onto its matching entry.

    The search pipelines build matching_tools from name and description only.
    An agent that finds a tool can use the server's declared behavior hints
    (readOnlyHint, destructiveHint) to decide whether to ask a person first, so
    the annotations are added here, in place, when the indexed tool has them.

    Args:
        matching_tools: Matching tool entries, each with a tool_name.
        indexed_tools: The server document's indexed tools.
    """
    annotations_by_name: dict[str, dict[str, Any]] = {}
    for tool in indexed_tools or []:
        annotations = stored_tool_annotations(tool)
        if annotations:
            annotations_by_name[tool.get("name", "")] = annotations
    if not annotations_by_name:
        return
    for tool in matching_tools or []:
        annotations = annotations_by_name.get(tool.get("tool_name", ""))
        if annotations:
            tool["annotations"] = annotations


def _grade_matching_tools(
    matching_tools: list[dict[str, Any]],
    query_tokens: list[str],
    entity_name: str = "",
) -> list[dict[str, Any]]:
    """Attach a graded relevance_score to tools the aggregation pipeline selected.

    The pipeline's $filter picks candidate tools by regex but does not score them,
    so Python is the single scorer on every search path (issue #1752). Tools that
    score 0.0 are dropped rather than returned with a meaningless score.

    Args:
        matching_tools: Tool entries from the pipeline, each with tool_name and description
        query_tokens: Tokenized query, already lowercased by _tokenize_query()
        entity_name: Server or virtual-server name, used only in the drop warning

    Returns:
        Graded tool entries sorted best first. Entries scoring 0.0 are omitted.
    """
    graded: list[dict[str, Any]] = []
    for tool in matching_tools:
        score = _score_tool_relevance(
            tool.get("tool_name") or "",
            tool.get("description") or "",
            query_tokens,
        )
        if score <= 0.0:
            continue
        graded_tool = dict(tool)
        graded_tool["relevance_score"] = score
        graded.append(graded_tool)

    graded.sort(key=lambda tool: tool["relevance_score"], reverse=True)

    # The regex $filter and _score_tool_relevance() are expected to agree on which
    # tools to keep. If they ever disagree, tools vanish from an agent's choices with
    # no error anywhere, so say so at INFO. On a healthy deployment this never fires.
    dropped = len(matching_tools) - len(graded)
    if dropped > 0:
        logger.info(
            "Tool grading dropped %d of %d matching tools for %s",
            dropped,
            len(matching_tools),
            entity_name or "<unnamed entity>",
        )

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Graded %d tools for %s: %s",
            len(graded),
            entity_name or "<unnamed entity>",
            [(tool["tool_name"], tool["relevance_score"]) for tool in graded],
        )

    return graded


def _build_status_filter(
    include_draft: bool = False,
    include_deprecated: bool = False,
    include_disabled: bool = False,
) -> dict:
    """Build MongoDB $match filter to exclude statuses and disabled entities.

    By default, draft, deprecated, and disabled assets are excluded from search.
    Existing documents without a status field are treated as active.
    Existing documents without is_enabled field are treated as enabled.

    Applied consistently across servers, agents, and skills.

    Args:
        include_draft: If True, include draft assets in results
        include_deprecated: If True, include deprecated assets in results
        include_disabled: If True, include disabled assets in results

    Returns:
        MongoDB filter dict (empty dict if no filtering needed)
    """
    conditions: list[dict] = []

    # Status filtering
    excluded_statuses = []
    if not include_draft:
        excluded_statuses.append("draft")
    if not include_deprecated:
        excluded_statuses.append("deprecated")

    if excluded_statuses:
        # Exclude listed statuses; documents missing the field are treated as active
        conditions.append(
            {
                "$or": [
                    {"status": {"$nin": excluded_statuses}},
                    {"status": {"$exists": False}},
                ]
            }
        )

    # Enabled filtering
    if not include_disabled:
        # Exclude disabled entities; documents missing is_enabled are treated as enabled
        conditions.append(
            {
                "$or": [
                    {"is_enabled": True},
                    {"is_enabled": {"$exists": False}},
                ]
            }
        )

    if not conditions:
        return {}

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


def _build_keyword_match_filter(
    token_regex: str,
    entity_types: list[str] | None = None,
) -> dict:
    """Build the $match filter for keyword matching across document fields.

    Args:
        token_regex: Regex pattern combining query tokens with OR
        entity_types: Optional list of entity types to filter

    Returns:
        MongoDB $match filter dict
    """
    match_filter: dict[str, Any] = {
        "$or": [
            {"name": {"$regex": token_regex, "$options": "i"}},
            {"path": {"$regex": token_regex, "$options": "i"}},
            {"description": {"$regex": token_regex, "$options": "i"}},
            {"tags": {"$regex": token_regex, "$options": "i"}},
            {"tools.name": {"$regex": token_regex, "$options": "i"}},
            {"tools.description": {"$regex": token_regex, "$options": "i"}},
            {"metadata_text": {"$regex": token_regex, "$options": "i"}},
        ]
    }
    if entity_types:
        match_filter["entity_type"] = {"$in": entity_types}
    return match_filter


def _build_exact_match_filter(
    exact_regex: str,
) -> dict:
    """Build the find() filter for documents holding a joined term in an identifier field.

    Same fields as _build_exact_match_stage() and _doc_identifier_texts()
    (issue #2184).

    Args:
        exact_regex: Pattern from _exact_term_regex(); its terms are re.escape'd.

    Returns:
        MongoDB filter dict
    """
    return {
        "$or": [
            {field: {"$regex": exact_regex, "$options": "i"}}
            for field in ("path", "name", "metadata_text", "tags")
        ]
    }


def _score_keyword_merge_doc(
    kw_doc: dict[str, Any],
    query_tokens: list[str],
) -> None:
    """Set text_boost and matching_tools on a document found outside the vector pipeline.

    Uses the same weights as the pipeline's boost stage: path (+5), name (+3),
    description (+2), tags (+1.5), and +1 per matching tool.

    Args:
        kw_doc: The document, changed in place.
        query_tokens: Tokenized query from _tokenize_query().
    """
    kw_text_boost = 0.0
    doc_name = (kw_doc.get("name") or "").lower()
    doc_path = (kw_doc.get("path") or "").lower()
    doc_desc = (kw_doc.get("description") or "").lower()
    doc_tags = [(t or "").lower() for t in kw_doc.get("tags", [])]

    for token in query_tokens:
        token_lower = token.lower()
        if token_lower in doc_path:
            kw_text_boost += 5.0  # Path match
        if token_lower in doc_name:
            kw_text_boost += 3.0  # Name match
        if token_lower in doc_desc:
            kw_text_boost += 2.0  # Description match
        if any(token_lower in tag for tag in doc_tags):
            kw_text_boost += 1.5  # Tags match

    matching_tools = []
    for tool in kw_doc.get("tools", []):
        t_name = tool.get("name") or ""
        t_desc = tool.get("description") or ""
        tool_score = _score_tool_relevance(t_name, t_desc, query_tokens)
        if tool_score > 0:
            kw_text_boost += 1.0
            matching_tools.append(
                {
                    "tool_name": t_name,
                    "description": t_desc,
                    "relevance_score": tool_score,
                    "match_context": t_desc or f"Tool: {t_name}",
                }
            )

    kw_doc["text_boost"] = kw_text_boost
    kw_doc["matching_tools"] = matching_tools


def _build_exact_match_stage(
    exact_regex: str,
) -> dict:
    """Build the $addFields stage that sets exact_match (issue #2184).

    exact_match is true when path, name, metadata_text or any tag holds a
    joined query term as a whole word. Keep in step with _doc_identifier_texts(),
    which checks the same fields in Python.

    Args:
        exact_regex: Pattern from _exact_term_regex(); its terms are re.escape'd.

    Returns:
        MongoDB $addFields pipeline stage dict
    """

    def _field_matches(field: str) -> dict:
        return {
            "$regexMatch": {
                "input": {"$ifNull": [field, ""]},
                "regex": exact_regex,
                "options": "i",
            }
        }

    tag_matches = {
        "$gt": [
            {
                "$size": {
                    "$filter": {
                        "input": {"$ifNull": ["$tags", []]},
                        "as": "tag",
                        "cond": _field_matches("$$tag"),
                    }
                }
            },
            0,
        ]
    }
    return {
        "$addFields": {
            "exact_match": {
                "$or": [
                    _field_matches("$path"),
                    _field_matches("$name"),
                    _field_matches("$metadata_text"),
                    tag_matches,
                ]
            }
        }
    }


def _build_text_boost_stage(
    token_regex: str,
) -> dict:
    """Build the $addFields stage for text boost calculation.

    Computes text_boost by matching query tokens against document fields:
    path (+5.0), name (+3.0), description (+2.0), tags (+1.5), metadata (+1.0), tools (+1.0).

    Args:
        token_regex: Regex pattern combining query tokens with OR

    Returns:
        MongoDB $addFields pipeline stage dict
    """
    return {
        "$addFields": {
            "text_boost": {
                "$add": [
                    # Path match: +5.0
                    {
                        "$cond": [
                            {
                                "$regexMatch": {
                                    "input": {"$ifNull": ["$path", ""]},
                                    "regex": token_regex,
                                    "options": "i",
                                }
                            },
                            5.0,
                            0.0,
                        ]
                    },
                    # Name match: +3.0
                    {
                        "$cond": [
                            {
                                "$regexMatch": {
                                    "input": {"$ifNull": ["$name", ""]},
                                    "regex": token_regex,
                                    "options": "i",
                                }
                            },
                            3.0,
                            0.0,
                        ]
                    },
                    # Description match: +2.0
                    {
                        "$cond": [
                            {
                                "$regexMatch": {
                                    "input": {"$ifNull": ["$description", ""]},
                                    "regex": token_regex,
                                    "options": "i",
                                }
                            },
                            2.0,
                            0.0,
                        ]
                    },
                    # Tags match: +1.5 if any tag matches
                    {
                        "$cond": [
                            {
                                "$gt": [
                                    {
                                        "$size": {
                                            "$filter": {
                                                "input": {"$ifNull": ["$tags", []]},
                                                "as": "tag",
                                                "cond": {
                                                    "$regexMatch": {
                                                        "input": "$$tag",
                                                        "regex": token_regex,
                                                        "options": "i",
                                                    }
                                                },
                                            }
                                        }
                                    },
                                    0,
                                ]
                            },
                            1.5,
                            0.0,
                        ]
                    },
                    # Metadata match: +1.0
                    {
                        "$cond": [
                            {
                                "$regexMatch": {
                                    "input": {"$ifNull": ["$metadata_text", ""]},
                                    "regex": token_regex,
                                    "options": "i",
                                }
                            },
                            1.0,
                            0.0,
                        ]
                    },
                    # Tools match: +1.0 per matching tool
                    {
                        "$size": {
                            "$filter": {
                                "input": {"$ifNull": ["$tools", []]},
                                "as": "tool",
                                "cond": {
                                    "$or": [
                                        {
                                            "$regexMatch": {
                                                "input": {"$ifNull": ["$$tool.name", ""]},
                                                "regex": token_regex,
                                                "options": "i",
                                            }
                                        },
                                        {
                                            "$regexMatch": {
                                                "input": {"$ifNull": ["$$tool.description", ""]},
                                                "regex": token_regex,
                                                "options": "i",
                                            }
                                        },
                                    ]
                                },
                            }
                        }
                    },
                ]
            },
            # Track matching tools for display
            "matching_tools": {
                "$map": {
                    "input": {
                        "$filter": {
                            "input": {"$ifNull": ["$tools", []]},
                            "as": "tool",
                            "cond": {
                                "$or": [
                                    {
                                        "$regexMatch": {
                                            "input": {"$ifNull": ["$$tool.name", ""]},
                                            "regex": token_regex,
                                            "options": "i",
                                        }
                                    },
                                    {
                                        "$regexMatch": {
                                            "input": {"$ifNull": ["$$tool.description", ""]},
                                            "regex": token_regex,
                                            "options": "i",
                                        }
                                    },
                                ]
                            },
                        }
                    },
                    "as": "tool",
                    # No relevance_score here. The aggregation selects candidates and
                    # Python grades them with _score_tool_relevance() (issue #1752).
                    "in": {
                        "tool_name": "$$tool.name",
                        "description": {"$ifNull": ["$$tool.description", ""]},
                        "match_context": {
                            "$cond": [
                                {"$ne": ["$$tool.description", None]},
                                "$$tool.description",
                                {"$concat": ["Tool: ", "$$tool.name"]},
                            ]
                        },
                    },
                }
            },
        }
    }


class DocumentDBSearchRepository(SearchRepositoryBase):
    """DocumentDB implementation with hybrid search (text + vector)."""

    def __init__(self):
        self._collection: AsyncIOMotorCollection | None = None
        self._collection_name = get_collection_name(
            f"mcp_embeddings_{settings.embeddings_model_dimensions}"
        )
        self._embedding_model = None
        self._embedding_unavailable: bool = False
        self._doc_count_cache: int | None = None
        self._tool_collection: AsyncIOMotorCollection | None = None
        self._tool_documents_complete: bool = False
        self._tool_documents_next_check: float = 0.0

    async def _get_collection(self) -> AsyncIOMotorCollection:
        """Get DocumentDB collection."""
        if self._collection is None:
            db = await get_documentdb_client()
            self._collection = db[self._collection_name]
        return self._collection

    async def _get_tool_collection(self) -> AsyncIOMotorCollection:
        """Get the tool-document collection, in the same database as the main one."""
        if getattr(self, "_tool_collection", None) is None:
            collection = await self._get_collection()
            self._tool_collection = collection.database[
                tool_collection_name(settings.embeddings_model_dimensions)
            ]
        return self._tool_collection

    async def _servers_without_tool_documents(self) -> list[str]:
        """Return the paths of indexed servers that have tools but no tool documents."""
        main_collection = await self._get_collection()
        tool_collection = await self._get_tool_collection()
        documented = set(await tool_collection.distinct("server_path"))
        servers = await main_collection.find(
            {
                "entity_type": "mcp_server",
                "tools": {"$elemMatch": {"name": {"$nin": [None, ""]}}},
            },
            {"_id": 1},
        ).to_list(length=None)
        return sorted(server["_id"] for server in servers if server["_id"] not in documented)

    async def _uses_tool_documents(
        self,
        entity_types: list[str] | None,
    ) -> bool:
        """Return True if this search should rank tools from their own documents.

        Startup does not re-index the catalog, so after an upgrade only servers
        indexed since then have tool documents. Ranking those alone would drop
        every other server's tools from the results. Until all servers have them,
        tools are lifted out of server hits as before.

        Once complete, the check is not repeated for the life of the process,
        because index_server writes the documents of every server it indexes.
        """
        if not _searches_tool_documents(entity_types):
            return False
        if self._tool_documents_complete:
            return True
        if time.monotonic() < self._tool_documents_next_check:
            return False
        self._tool_documents_next_check = time.monotonic() + TOOL_DOCUMENTS_RECHECK_SECONDS
        try:
            waiting = await self._servers_without_tool_documents()
        except Exception as e:
            logger.warning(f"Could not check tool documents; using tools from server hits: {e}")
            return False
        if waiting:
            logger.warning(
                "%d servers have no tool search documents yet, so tools are ranked from "
                "server hits. Re-index the paths listed by GET /api/admin/embeddings/missing.",
                len(waiting),
            )
            return False
        self._tool_documents_complete = True
        return True

    async def _embed_tool_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> int:
        """Set each document's embedding in one batch call; return how many got one.

        If the batch fails, each document is retried on its own (trimmed when
        long), so one oversized tool cannot leave its whole server without
        vectors. A document whose embedding still fails is stored without one,
        and keyword search still finds it.
        """
        if not documents:
            return 0
        texts = [doc["text_for_embedding"] for doc in documents]
        vectors = await self._embed_texts(
            texts, context=f"{len(texts)} tool documents", latch_unavailable=False
        )
        if vectors is None:
            vectors = [
                await self._embed_with_trim_retry(
                    EmbeddingText(head=[doc["text_for_embedding"]]),
                    context=f"tool {doc['_id']!r}",
                )
                for doc in documents
            ]
        metadata = embedding_config.get_embedding_metadata()
        for doc, vector in zip(documents, vectors, strict=True):
            doc["embedding"] = vector or []
            doc["embedding_metadata"] = metadata
        return sum(1 for doc in documents if doc["embedding"])

    async def _sync_tool_documents(
        self,
        server_path: str,
        server_info: dict[str, Any],
        tools: list[dict[str, Any]],
        is_enabled: bool,
    ) -> None:
        """Write a server's tool documents, reusing vectors whose text is unchanged.

        Every document is rewritten, so the enabled flag, status, schema and
        annotations always match the server; only tools whose embedded text or
        embedding model changed are embedded again. Tools the server no longer has are deleted.

        Failures are logged, not raised. Tool documents are derived from the
        server record, the next index_server call rebuilds them, and while they
        are missing, search ranks tools inside server hits as before.

        While tool documents are switched off, nothing is written or embedded,
        but documents left from when they were on still get the server's
        enabled flag and status. Otherwise a server enabled or disabled in that
        time would keep its old flag in search once they are switched back on.
        """
        if not settings.search_tool_documents_enabled:
            await self._update_tool_document_state(server_path, server_info, is_enabled)
            return
        started = time.perf_counter()
        try:
            collection = await self._get_tool_collection()
            documents = build_tool_documents(server_path, server_info, tools, is_enabled)
            stored = await collection.find(
                {"server_path": server_path},
                {"content_hash": 1, "embedding": 1, "embedding_metadata": 1},
            ).to_list(length=None)
            stored_by_id = {doc["_id"]: doc for doc in stored}
            metadata = embedding_config.get_embedding_metadata()
            to_embed: list[dict[str, Any]] = []
            for doc in documents:
                previous = stored_by_id.get(doc["_id"])
                if (
                    previous
                    and previous.get("content_hash") == doc["content_hash"]
                    and previous.get("embedding")
                    and _is_same_embedding_model(previous.get("embedding_metadata"), metadata)
                ):
                    doc["embedding"] = previous["embedding"]
                    doc["embedding_metadata"] = metadata
                else:
                    to_embed.append(doc)
            embedded = await self._embed_tool_documents(to_embed)
            if documents:
                await collection.bulk_write(
                    [ReplaceOne({"_id": doc["_id"]}, doc, upsert=True) for doc in documents],
                    ordered=False,
                )
            kept_ids = [doc["_id"] for doc in documents]
            await collection.delete_many({"server_path": server_path, "_id": {"$nin": kept_ids}})
            logger.info(
                "Indexed %d tool documents for server '%s' (%d embedded, %d reused) in %.2fs",
                len(documents),
                server_path,
                embedded,
                len(documents) - len(to_embed),
                time.perf_counter() - started,
            )
        except Exception as e:
            # Broad on purpose (see the docstring): server indexing must not fail
            # because its derived tool documents could not be written.
            logger.error(
                f"Failed to index tool documents for server '{server_path}': {e}",
                exc_info=True,
            )

    async def _update_tool_document_state(
        self,
        server_path: str,
        server_info: dict[str, Any],
        is_enabled: bool,
    ) -> None:
        """Copy a server's enabled flag and status onto its existing tool documents."""
        try:
            collection = await self._get_tool_collection()
            result = await collection.update_many(
                {"server_path": server_path},
                {
                    "$set": {
                        "is_enabled": is_enabled,
                        "status": server_info.get("status", "active"),
                    }
                },
            )
            if result.modified_count:
                logger.info(
                    f"Updated the state of {result.modified_count} tool documents "
                    f"for '{server_path}' while tool documents are off"
                )
        except Exception as e:
            # Broad on purpose, as in _sync_tool_documents.
            logger.error(
                f"Failed to update tool document state for '{server_path}': {e}",
                exc_info=True,
            )

    async def _remove_tool_documents(
        self,
        server_path: str,
    ) -> bool:
        """Delete every tool document of a server; return False if the delete failed.

        Runs whatever the setting says, so documents written while it was on do
        not outlive their server after it is switched off.
        """
        try:
            collection = await self._get_tool_collection()
            result = await collection.delete_many({"server_path": server_path})
        except Exception as e:
            logger.error(
                f"Failed to remove tool documents for '{server_path}': {e}",
                exc_info=True,
            )
            return False
        if result.deleted_count:
            logger.info(f"Removed {result.deleted_count} tool documents for '{server_path}'")
        return True

    async def _vector_search_tools(
        self,
        query_embedding: list[float],
        query_tokens: list[str],
        limit: int,
        status_filter: dict,
    ) -> list[dict[str, Any]] | None:
        """Rank tool documents found by DocumentDB vector search.

        Keyword overlap re-ranks the vector candidates rather than adding its own.
        A separate keyword query would have to be capped, and without a score to
        sort on it returns the first matches in storage order: among thousands of
        tools sharing a word such as "search", an arbitrary set, any of which rank
        fusion could lift into the results.

        Returns None when there is nothing to rank, such as before the tool
        documents are built, so the caller falls back to tools from server hits.
        An error from a backend without vector search is raised, so search()
        falls back to the client-side path, which ranks tool documents itself.
        """
        k_candidates = min(
            limit * settings.vector_search_overrequest,
            max(1, settings.vector_search_ef_search // 2),
        )
        pipeline: list[dict[str, Any]] = [
            {
                "$search": {
                    "vectorSearch": {
                        "vector": query_embedding,
                        "path": "embedding",
                        "similarity": "cosine",
                        "k": k_candidates,
                        "efSearch": settings.vector_search_ef_search,
                    }
                }
            }
        ]
        if status_filter:
            pipeline.append({"$match": status_filter})
        try:
            collection = await self._get_tool_collection()
            documents = await collection.aggregate(pipeline).to_list(length=k_candidates)
        except Exception as e:
            if "vectorSearch" in str(e) or "$search" in str(e):
                raise
            logger.warning(f"Tool document search failed; using tools from server hits: {e}")
            return None
        if not documents:
            return None
        return _rank_tool_documents(documents, query_embedding, query_tokens, limit)

    async def _client_side_search_tools(
        self,
        query_embedding: list[float],
        query_tokens: list[str],
        limit: int,
        status_filter: dict,
    ) -> list[dict[str, Any]] | None:
        """Rank every tool document in Python, for backends without vector search.

        Returns None when there are no tool documents or they cannot be read, so
        the caller falls back to tools from server hits.
        """
        try:
            collection = await self._get_tool_collection()
            documents = await collection.find(status_filter or {}).to_list(length=None)
        except Exception as e:
            logger.warning(f"Tool document search failed; using tools from server hits: {e}")
            return None
        if not documents:
            return None
        logger.info("Client-side tool search: ranking %d tool documents", len(documents))
        return _rank_tool_documents(documents, query_embedding, query_tokens, limit)

    async def _cached_doc_count(self) -> int:
        """Total indexed documents, cached for the life of the process.

        Used to report how much of the corpus a vector search covered. The count
        moves slowly relative to search traffic, so a per-process cache is
        enough and keeps this off the request path (issue #1751).

        Returns:
            Document count in the embeddings collection, or 0 if it cannot be read.
        """
        if self._doc_count_cache is None:
            try:
                collection = await self._get_collection()
                self._doc_count_cache = await collection.count_documents({})
            except Exception as exc:
                logger.debug("Could not count documents for coverage logging: %s", exc)
                return 0
        return self._doc_count_cache

    async def _get_embedding_model(self):
        """Lazy load embedding model."""
        if self._embedding_model is None:
            from ...embeddings import create_embeddings_client

            token_provider = None
            if (
                settings.embeddings_provider.lower() == "litellm"
                and (settings.embeddings_auth_mode or "").lower() == "idp"
            ):
                from ...embeddings.token_provider import (
                    EmbeddingsTokenProvider,
                    _require_idp_settings,
                )

                _require_idp_settings(
                    token_endpoint=settings.embeddings_idp_token_endpoint,
                    client_id=settings.embeddings_idp_client_id,
                    client_secret=settings.embeddings_idp_client_secret,
                    allow_insecure=settings.embeddings_idp_allow_insecure,
                )
                token_provider = EmbeddingsTokenProvider(
                    token_endpoint=settings.embeddings_idp_token_endpoint,
                    client_id=settings.embeddings_idp_client_id,
                    client_secret=settings.embeddings_idp_client_secret,
                    scope=settings.embeddings_idp_scope,
                    timeout_seconds=settings.embeddings_idp_timeout_seconds,
                    allow_insecure=settings.embeddings_idp_allow_insecure,
                ).get_token

            self._embedding_model = create_embeddings_client(
                provider=settings.embeddings_provider,
                model_name=settings.embeddings_model_name,
                model_dir=settings.embeddings_model_dir,
                api_key=settings.embeddings_api_key,
                api_base=settings.embeddings_api_base,
                aws_region=settings.embeddings_aws_region,
                embedding_dimension=settings.embeddings_model_dimensions,
                token_provider=token_provider,
                response_format=settings.embeddings_response_format,
                extra_headers=settings.embeddings_extra_headers,
                request_timeout_seconds=settings.embeddings_request_timeout_seconds,
                max_retries=settings.embeddings_max_retries,
            )
        return self._embedding_model

    async def _embed_texts(
        self,
        texts: list[str],
        *,
        context: str,
        latch_unavailable: bool = True,
    ) -> list[list[float]] | None:
        """Encode texts using the lazy-loaded embedding model.

        Single funnel for every embedding call in this repository so the
        embedding-invariant (query and corpus must use the same model)
        holds structurally — there is exactly one encoder, used by both
        index_* and search/dedup paths.

        Args:
            texts: strings to encode.
            context: short human-readable label included in the warning
                log line on failure (e.g. ``"server 'github'"``,
                ``"hybrid search query"``). Helps operators trace which
                call path tripped the _embedding_unavailable latch.
            latch_unavailable: when True (default), an exception from
                ``model.encode()`` flips ``_embedding_unavailable`` so
                subsequent calls short-circuit. ``index_*`` callers pass
                False because they want to keep trying for later docs;
                ``search`` and ``dedup`` callers want the latch.

        Returns:
            A list of vectors (one per input) on success, or ``None`` on
            failure (exception or latch already set).
        """
        if latch_unavailable and self._embedding_unavailable:
            return None
        try:
            model = await self._get_embedding_model()
            # Offload to a worker thread. encode() is synchronous and CPU-bound,
            # so calling it directly blocked the event loop for its whole
            # duration and stalled every other request on this worker,
            # including health checks and auth (issue #1751).
            async with _get_encode_semaphore():
                vectors = await asyncio.to_thread(model.encode, texts)
            return [v.tolist() for v in vectors]
        except Exception as exc:
            logger.warning(
                "Embedding model unavailable for %s: %s",
                context,
                exc,
            )
            if latch_unavailable:
                self._embedding_unavailable = True
            return None

    def _retry_max_input_chars(self) -> int:
        """Return the trim target for a retry: the setting, or the model's default."""
        if settings.embeddings_retry_max_input_chars:
            return settings.embeddings_retry_max_input_chars
        return default_retry_max_input_chars(settings.embeddings_model_name)

    async def _embed_with_trim_retry(
        self,
        embedding_text: EmbeddingText,
        context: str,
    ) -> list[float]:
        """Embed the full text, and retry once trimmed if it fails and is over the target.

        The first attempt always sends the full text, so every entry that embeds
        today is unchanged. Only a failed attempt on text longer than the trim
        target is retried, once, with the text trimmed (issue #1917). A failure on
        shorter text is not retried: length cannot be the cause. This needs no
        provider-specific error parsing.

        Args:
            embedding_text: The entry's text, as parts.
            context: Label for log lines, for example "server 'github'".

        Returns:
            The vector, or an empty list if both attempts failed (the caller stores
            the entry without a vector, so keyword search still finds it).
        """
        full_text = embedding_text.full()
        # latch_unavailable=False: indexing failures should not poison
        # the latch for later docs in the same batch.
        vectors = await self._embed_texts([full_text], context=context, latch_unavailable=False)
        if vectors:
            return vectors[0]

        max_chars = self._retry_max_input_chars()
        if len(full_text) <= max_chars:
            return []

        trimmed_text = embedding_text.trimmed(max_chars)
        logger.warning(
            "Embedding failed for %s with %d characters; retrying once trimmed to %d "
            "characters (EMBEDDINGS_RETRY_MAX_INPUT_CHARS target %d)",
            context,
            len(full_text),
            len(trimmed_text),
            max_chars,
        )
        vectors = await self._embed_texts(
            [trimmed_text],
            context=f"{context} (trimmed retry)",
            latch_unavailable=False,
        )
        return vectors[0] if vectors else []

    async def initialize(self) -> None:
        """Initialize the search service and create vector index."""
        logger.info(f"Initializing DocumentDB hybrid search on collection: {self._collection_name}")
        collection = await self._get_collection()

        try:
            indexes = await collection.list_indexes().to_list(length=100)
            index_names = [idx["name"] for idx in indexes]

            if "embedding_vector_idx" not in index_names:
                await self._create_vector_index(collection)
            else:
                logger.info("Vector index already exists")

            if "path_idx" not in index_names:
                await collection.create_index([("path", 1)], name="path_idx", unique=True)
                logger.info("Created path index")

        except Exception as e:
            logger.error(f"Failed to initialize search indexes: {e}", exc_info=True)

        if settings.search_tool_documents_enabled:
            await self._initialize_tool_collection()

    async def _create_vector_index(
        self,
        collection: AsyncIOMotorCollection,
    ) -> None:
        """Create the HNSW vector index, or a plain index where vectors are unsupported."""
        try:
            logger.info(f"Creating HNSW vector index on {collection.name}...")
            await collection.create_index(
                [("embedding", "vector")],
                name="embedding_vector_idx",
                vectorOptions={
                    "type": "hnsw",
                    "similarity": "cosine",
                    "dimensions": settings.embeddings_model_dimensions,
                    "m": 16,
                    "efConstruction": 128,
                },
            )
            logger.info("Created HNSW vector index")
        except Exception as vector_error:
            # Check if this is a MongoDB CE error (vectorOptions not supported)
            if "vectorOptions" in str(
                vector_error
            ) or "not valid for an index specification" in str(vector_error):
                logger.warning(
                    "Vector indexes not supported (MongoDB CE detected). "
                    "Creating regular index on embedding field."
                )
                # Create a regular index on the embedding field for faster retrieval
                await collection.create_index([("embedding", 1)], name="embedding_vector_idx")
                logger.info("Created regular embedding index")
            else:
                # Re-raise if it's a different error
                raise vector_error

    async def _initialize_tool_collection(self) -> None:
        """Create the tool-document collection's vector and server indexes."""
        try:
            collection = await self._get_tool_collection()
            indexes = await collection.list_indexes().to_list(length=100)
            index_names = [idx["name"] for idx in indexes]
            if "embedding_vector_idx" not in index_names:
                await self._create_vector_index(collection)
            if "server_path_idx" not in index_names:
                await collection.create_index([("server_path", 1)], name="server_path_idx")
                logger.info("Created server_path index for tool documents")
        except Exception as e:
            logger.error(f"Failed to initialize tool document indexes: {e}", exc_info=True)

    async def index_server(
        self,
        path: str,
        server_info: dict[str, Any],
        is_enabled: bool = False,
        skip_if_unchanged: bool = False,
    ) -> bool:
        """Index a server for search.

        Args:
            skip_if_unchanged: When True (used during startup), skip embedding
                generation if the existing document has the same content hash.
                This avoids redundant embedding API calls on every boot.

        Returns:
            True if the entry is stored with an embedding. False if the embedding
            call failed (the entry is stored without a vector, so it is still found
            by keyword search) or the write failed. Callers that only index can
            ignore this; reindex_paths uses it to report failures honestly.
        """
        import hashlib

        collection = await self._get_collection()

        embedding_text = EmbeddingText(
            head=[server_info.get("server_name", ""), server_info.get("description", "")]
        )

        # Coerce null to empty: a server updated via PUT can carry an explicit
        # tags/tool_list of None, and dict.get(key, default) returns None (not
        # the default) when the key is present-but-None.
        tags = server_info.get("tags") or []
        if tags:
            embedding_text.head.append("Tags: " + ", ".join(tags))

        # Search feeds model-facing discovery (search_registry,
        # intelligent_tool_finder), so tools that only an MCP App page may call
        # are not indexed.
        searchable_tools = model_visible_tools(server_info.get("tool_list"))
        for tool in searchable_tools:
            embedding_text.items.append((tool.get("name") or "", tool.get("description") or ""))

        # Include custom metadata key-value pairs in embedding text
        metadata = server_info.get("metadata", {})
        if isinstance(metadata, dict) and metadata:
            for key, value in metadata.items():
                embedding_text.tail.append(f"{key}: {value}")

        text_for_embedding = embedding_text.full()
        # The page addresses are stored on the indexed tools but are not part of
        # the embedding text, so they join the hash. Otherwise a startup reindex
        # (skip_if_unchanged) keeps an entry written before the addresses existed.
        hashed_content = (
            text_for_embedding
            + _mcp_app_hash_suffix(searchable_tools)
            + _annotation_hash_suffix(searchable_tools)
        )
        content_hash = hashlib.sha256(hashed_content.encode()).hexdigest()[:16]

        # Skip re-embedding if content hasn't changed (startup optimization)
        if skip_if_unchanged:
            existing = await collection.find_one(
                {"_id": path},
                {"content_hash": 1, "is_enabled": 1, "embedding": 1},
            )
            if (
                existing
                and existing.get("content_hash") == content_hash
                and existing.get("embedding")
            ):
                # Content unchanged and embedding exists; just update is_enabled if needed
                if existing.get("is_enabled") != is_enabled:
                    await collection.update_one({"_id": path}, {"$set": {"is_enabled": is_enabled}})
                # Tool documents keep their own hashes, so this re-embeds only
                # tools that changed, and builds any that are missing.
                await self._sync_tool_documents(path, server_info, searchable_tools, is_enabled)
                return True

        # Flatten metadata into a searchable text field for keyword matching
        metadata_text = flatten_metadata_to_text(metadata)

        embedding = await self._embed_with_trim_retry(
            embedding_text,
            context=f"server {server_info.get('server_name', path)!r}",
        )

        doc = {
            "_id": path,
            "entity_type": "mcp_server",
            "path": path,
            "name": server_info.get("server_name", ""),
            "description": server_info.get("description", ""),
            "tags": server_info.get("tags") or [],
            "metadata_text": metadata_text,
            "is_enabled": is_enabled,
            "status": server_info.get("status", "active"),
            "text_for_embedding": text_for_embedding,
            "content_hash": content_hash,
            "embedding": embedding,
            "embedding_metadata": embedding_config.get_embedding_metadata(),
            "tools": [
                {
                    "name": t.get("name"),
                    "description": t.get("description"),
                    # Support both "inputSchema" (MCP standard) and "schema" (legacy)
                    "inputSchema": t.get("inputSchema") or t.get("schema", {}),
                    # MCP Apps: the ui:// page this tool opens, or None.
                    "ui_resource_uri": stored_ui_resource_uri(t),
                    # MCP behavior hints the server declared, or None.
                    "annotations": stored_tool_annotations(t),
                }
                for t in searchable_tools
            ],
            "metadata": server_info,
            "indexed_at": server_info.get("updated_at", server_info.get("registered_at")),
        }

        try:
            await collection.replace_one({"_id": path}, doc, upsert=True)
            logger.info(f"Indexed server '{server_info.get('server_name')}' for search")
            stored = True
        except Exception as e:
            logger.error(f"Failed to index server in search: {e}", exc_info=True)
            stored = False
        await self._sync_tool_documents(path, server_info, searchable_tools, is_enabled)
        return stored and bool(embedding)

    async def index_agent(
        self,
        path: str,
        agent_card: AgentCard,
        is_enabled: bool = False,
        skip_if_unchanged: bool = False,
    ) -> bool:
        """Index an agent for search.

        Returns:
            True if the entry is stored with an embedding. False if the embedding
            call failed (the entry is stored without a vector, so it is still found
            by keyword search) or the write failed. Callers that only index can
            ignore this; reindex_paths uses it to report failures honestly.
        """
        import hashlib

        collection = await self._get_collection()

        embedding_text = EmbeddingText(head=[agent_card.name, agent_card.description or ""])

        tags = agent_card.tags or []
        if tags:
            embedding_text.head.append("Tags: " + ", ".join(tags))

        # Include capability keys (feature flags like "streaming")
        if agent_card.capabilities:
            embedding_text.head.append("Capabilities: " + ", ".join(agent_card.capabilities))

        # Include skill names and descriptions for better semantic search
        if agent_card.skills:
            for skill in agent_card.skills:
                embedding_text.items.append((skill.name or "", skill.description or ""))

        text_for_embedding = embedding_text.full()
        content_hash = hashlib.sha256(text_for_embedding.encode()).hexdigest()[:16]

        if skip_if_unchanged:
            existing = await collection.find_one(
                {"_id": path},
                {"content_hash": 1, "is_enabled": 1, "embedding": 1},
            )
            if (
                existing
                and existing.get("content_hash") == content_hash
                and existing.get("embedding")
            ):
                if existing.get("is_enabled") != is_enabled:
                    await collection.update_one({"_id": path}, {"$set": {"is_enabled": is_enabled}})
                return True

        embedding = await self._embed_with_trim_retry(
            embedding_text,
            context=f"agent {agent_card.name!r}",
        )

        # Flatten agent metadata for keyword search
        agent_metadata = getattr(agent_card, "metadata", None) or {}
        agent_metadata_text = flatten_metadata_to_text(agent_metadata)

        doc = {
            "_id": path,
            "entity_type": "a2a_agent",
            "path": path,
            "name": agent_card.name,
            "description": agent_card.description or "",
            "tags": agent_card.tags or [],
            "metadata_text": agent_metadata_text,
            "is_enabled": is_enabled,
            "status": getattr(agent_card, "status", "active"),
            "text_for_embedding": text_for_embedding,
            "content_hash": content_hash,
            "embedding": embedding,
            "embedding_metadata": embedding_config.get_embedding_metadata(),
            "capabilities": agent_card.capabilities or [],
            "metadata": agent_card.model_dump(mode="json"),
            "indexed_at": agent_card.updated_at or agent_card.registered_at,
        }

        try:
            await collection.replace_one({"_id": path}, doc, upsert=True)
            logger.info(f"Indexed agent '{agent_card.name}' for search")
            return bool(embedding)
        except Exception as e:
            logger.error(f"Failed to index agent in search: {e}", exc_info=True)
            return False

    async def index_skill(
        self,
        path: str,
        skill: Any,
        is_enabled: bool = False,
        skip_if_unchanged: bool = False,
    ) -> bool:
        """Index a skill for semantic search.

        Args:
            path: Skill path (e.g., /skills/pdf-processing)
            skill: SkillCard object
            is_enabled: Whether skill is enabled
            skip_if_unchanged: Skip embedding if content hash matches existing doc

        Returns:
            True if the entry is stored with an embedding. False if the embedding
            call failed (the entry is stored without a vector, so it is still found
            by keyword search) or the write failed. Callers that only index can
            ignore this; reindex_paths uses it to report failures honestly.
        """
        import hashlib

        collection = await self._get_collection()

        # Compose text for embedding
        text_parts = [
            skill.name,
            skill.description,
        ]

        if skill.tags:
            text_parts.append(f"Tags: {', '.join(skill.tags)}")

        if skill.compatibility:
            text_parts.append(f"Compatibility: {skill.compatibility}")

        if skill.target_agents:
            text_parts.append(f"For: {', '.join(skill.target_agents)}")

        if skill.metadata and skill.metadata.author:
            text_parts.append(f"Author: {skill.metadata.author}")

        if skill.metadata and skill.metadata.extra:
            extra_text = flatten_metadata_to_text(skill.metadata.extra)
            if extra_text:
                text_parts.append(extra_text)

        # No per-item descriptions: a retry trims by a hard cut at a word boundary.
        embedding_text = EmbeddingText(head=text_parts)
        text_for_embedding = embedding_text.full()
        content_hash = hashlib.sha256(text_for_embedding.encode()).hexdigest()[:16]

        if skip_if_unchanged:
            existing = await collection.find_one(
                {"_id": path},
                {"content_hash": 1, "is_enabled": 1, "embedding": 1},
            )
            if (
                existing
                and existing.get("content_hash") == content_hash
                and existing.get("embedding")
            ):
                if existing.get("is_enabled") != is_enabled:
                    await collection.update_one({"_id": path}, {"$set": {"is_enabled": is_enabled}})
                return True

        embedding = await self._embed_with_trim_retry(
            embedding_text,
            context=f"skill {skill.name!r}",
        )

        # Handle visibility enum
        visibility_value = skill.visibility
        if hasattr(visibility_value, "value"):
            visibility_value = visibility_value.value

        # Flatten skill metadata for keyword search
        skill_metadata_parts = []
        if skill.metadata and skill.metadata.author:
            skill_metadata_parts.append(f"author {skill.metadata.author}")
        if skill.metadata and skill.metadata.version:
            skill_metadata_parts.append(f"version {skill.metadata.version}")
        if skill.metadata and skill.metadata.extra:
            extra_text = flatten_metadata_to_text(skill.metadata.extra)
            if extra_text:
                skill_metadata_parts.append(extra_text)
        if skill.registry_name:
            skill_metadata_parts.append(f"registry {skill.registry_name}")
        skill_metadata_text = " ".join(skill_metadata_parts)

        # Build search document
        search_doc = {
            "_id": path,
            "entity_type": "skill",
            "path": path,
            "name": skill.name,
            "description": skill.description,
            "tags": skill.tags or [],
            "metadata_text": skill_metadata_text,
            "is_enabled": is_enabled,
            "visibility": visibility_value,
            "allowed_groups": skill.allowed_groups or [],
            "owner": skill.owner,
            "status": getattr(skill, "status", "active"),
            "text_for_embedding": text_for_embedding,
            "content_hash": content_hash,
            "embedding": embedding,
            "embedding_metadata": embedding_config.get_embedding_metadata(),
            "metadata": {
                "skill_md_url": str(skill.skill_md_url),
                "skill_md_raw_url": str(skill.skill_md_raw_url) if skill.skill_md_raw_url else None,
                "author": skill.metadata.author if skill.metadata else None,
                "version": skill.metadata.version if skill.metadata else None,
                "compatibility": skill.compatibility,
                "target_agents": skill.target_agents or [],
                "registry_name": skill.registry_name,
            },
            "indexed_at": skill.updated_at or skill.created_at,
        }

        # Upsert to search collection
        try:
            await collection.replace_one({"_id": path}, search_doc, upsert=True)
            logger.info(f"Indexed skill for search: {path}")
            return bool(embedding)
        except Exception as e:
            logger.error(f"Failed to index skill in search: {e}", exc_info=True)
            return False

    async def index_custom_entity(
        self,
        record: Any,
        descriptor: Any,
    ) -> None:
        """Index a custom entity record for semantic search.

        Mirrors index_skill, but assembles the embedding text from descriptor
        fields flagged ``semantic`` and routes the remaining fields into
        ``metadata_text`` for keyword-search boosting.

        Args:
            record: CustomEntityRecord to index.
            descriptor: CustomTypeDescriptor describing the record's type.
        """
        import hashlib

        collection = await self._get_collection()

        # Semantic fields -> embedding text (vector search).
        text_parts = [record.name]
        if record.description:
            text_parts.append(record.description)
        for f in descriptor.fields:
            if f.semantic and f.name in record.attributes:
                val = record.attributes[f.name]
                text_parts.append(", ".join(val) if isinstance(val, list) else str(val))
        if record.tags:
            text_parts.append("Tags: " + ", ".join(record.tags))
        # No per-item descriptions: a retry trims by a hard cut at a word boundary.
        embedding_text = EmbeddingText(head=text_parts)
        text_for_embedding = embedding_text.full()
        content_hash = hashlib.sha256(text_for_embedding.encode()).hexdigest()[:16]

        # Non-semantic fields -> metadata_text (keyword-search boost).
        metadata_parts: list[str] = []
        for f in descriptor.fields:
            if not f.semantic and f.name in record.attributes:
                val = record.attributes[f.name]
                if isinstance(val, list):
                    metadata_parts.append(f"{f.name}: {', '.join(str(x) for x in val)}")
                elif isinstance(val, bool):
                    pass  # booleans don't help keyword search
                elif val is not None:
                    metadata_parts.append(f"{f.name}: {val}")
        metadata_text = " | ".join(metadata_parts) if metadata_parts else ""

        embedding = await self._embed_with_trim_retry(
            embedding_text,
            context=f"custom {record.entity_type}",
        )

        search_doc = {
            "_id": record.path,
            "entity_type": record.entity_type,
            "path": record.path,
            "name": record.name,
            "description": record.description or "",
            "tags": record.tags or [],
            "metadata_text": metadata_text,
            "is_enabled": record.is_enabled,
            "visibility": record.visibility,
            "allowed_groups": record.allowed_groups or [],
            "owner": record.owner,
            "text_for_embedding": text_for_embedding,
            "content_hash": content_hash,
            "embedding": embedding,
            "embedding_metadata": embedding_config.get_embedding_metadata(),
            "indexed_at": record.updated_at or record.created_at,
        }

        try:
            await collection.replace_one({"_id": record.path}, search_doc, upsert=True)
            logger.info(f"Indexed custom entity for search: {record.path}")
        except Exception as e:
            logger.error(f"Failed to index custom entity in search: {e}", exc_info=True)

    async def delete_custom_entity_index(
        self,
        path: str,
    ) -> None:
        """Remove a single custom record's embedding (called on record DELETE)."""
        collection = await self._get_collection()
        try:
            result = await collection.delete_one({"_id": path})
            if result.deleted_count > 0:
                logger.info(f"Removed custom entity '{path}' from search index")
        except Exception as e:
            logger.error(f"Failed to remove custom entity from search index: {e}", exc_info=True)

    async def delete_custom_entity_index_by_type(
        self,
        entity_type: str,
    ) -> int:
        """Bulk-remove all embeddings for a type (first step of delete-type cascade)."""
        collection = await self._get_collection()
        try:
            result = await collection.delete_many({"entity_type": entity_type})
            logger.info(
                f"Removed {result.deleted_count} custom entity embeddings of type {entity_type}"
            )
            return result.deleted_count
        except Exception as e:
            logger.error(
                f"Failed to bulk-remove custom entity embeddings for type {entity_type}: {e}",
                exc_info=True,
            )
            return 0

    async def index_virtual_server(
        self,
        path: str,
        virtual_server: Any,
        is_enabled: bool = False,
    ) -> None:
        """Index a virtual server for semantic search.

        Args:
            path: Virtual server path (e.g., /virtual/dev-essentials)
            virtual_server: VirtualServerConfig object
            is_enabled: Whether virtual server is enabled
        """
        # Lazy import to avoid circular dependency
        from ...services.server_service import server_service

        collection = await self._get_collection()

        # Get backend server paths for metadata
        backend_paths = list(
            {mapping.backend_server_path for mapping in virtual_server.tool_mappings}
        )

        # Fetch tool descriptions from backend servers
        # Build a map: backend_path -> {tool_name -> description}
        backend_tool_descriptions: dict[str, dict[str, str]] = {}
        for backend_path in backend_paths:
            try:
                server_info = await server_service.get_server_info(backend_path)
                if server_info:
                    tool_list = server_info.get("tool_list", [])
                    backend_tool_descriptions[backend_path] = {
                        tool.get("name", ""): tool.get("description", "") for tool in tool_list
                    }
            except Exception as e:
                logger.warning(f"Failed to fetch tools from backend {backend_path}: {e}")
                backend_tool_descriptions[backend_path] = {}

        # Compose text for embedding
        embedding_text = EmbeddingText(
            head=[virtual_server.server_name, virtual_server.description or ""]
        )

        # Add tags
        if virtual_server.tags:
            embedding_text.head.append(f"Tags: {', '.join(virtual_server.tags)}")

        # Build tools array and collect text for embedding
        tools = []
        tool_names = []
        for mapping in virtual_server.tool_mappings:
            display_name = mapping.alias or mapping.tool_name
            tool_names.append(display_name)

            # Use description_override if set, otherwise get from backend
            if mapping.description_override:
                description = mapping.description_override
            else:
                backend_tools = backend_tool_descriptions.get(mapping.backend_server_path, {})
                description = backend_tools.get(mapping.tool_name, "")

            # Add description to embedding text
            # Names go in the trailing "Tools:" list, so the item carries only
            # the description.
            if description:
                embedding_text.items.append(("", description))

            tools.append(
                {
                    "name": display_name,
                    "description": description,
                    "backend_server": mapping.backend_server_path,
                }
            )

        if tool_names:
            embedding_text.tail.append(f"Tools: {', '.join(tool_names)}")

        text_for_embedding = embedding_text.full()

        embedding = await self._embed_with_trim_retry(
            embedding_text,
            context=f"virtual server {virtual_server.server_name!r}",
        )

        # Flatten virtual server metadata for keyword search
        vs_metadata_parts = []
        if virtual_server.created_by:
            vs_metadata_parts.append(f"created_by {virtual_server.created_by}")
        vs_metadata_text = " ".join(vs_metadata_parts)

        # Build search document
        search_doc = {
            "_id": path,
            "entity_type": "virtual_server",
            "path": path,
            "name": virtual_server.server_name,
            "description": virtual_server.description or "",
            "tags": virtual_server.tags or [],
            "metadata_text": vs_metadata_text,
            "is_enabled": is_enabled,
            "text_for_embedding": text_for_embedding,
            "embedding": embedding,
            "embedding_metadata": embedding_config.get_embedding_metadata(),
            "tools": tools,
            "metadata": {
                "server_name": virtual_server.server_name,
                "num_tools": len(virtual_server.tool_mappings),
                "backend_count": len(backend_paths),
                "backend_paths": backend_paths,
                "required_scopes": virtual_server.required_scopes,
                "supported_transports": virtual_server.supported_transports,
                "created_by": virtual_server.created_by,
            },
            "indexed_at": virtual_server.updated_at or virtual_server.created_at,
        }

        # Upsert to search collection
        try:
            await collection.replace_one({"_id": path}, search_doc, upsert=True)
            logger.info(f"Indexed virtual server for search: {path}")
        except Exception as e:
            logger.error(f"Failed to index virtual server in search: {e}", exc_info=True)

    async def search_by_tags(
        self,
        tags: list[str],
        entity_types: list[str] | None = None,
        max_results: int = 10,
        include_draft: bool = False,
        include_deprecated: bool = False,
        include_disabled: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Search entities by exact tag match using a direct DB query."""
        collection = await self._get_collection()

        # Build a case-insensitive match for ALL tags
        tag_conditions: list[dict[str, Any]] = [
            {"tags": {"$regex": f"^{re.escape(tag)}$", "$options": "i"}} for tag in tags
        ]

        # Add lifecycle status and enabled filter
        status_filter = _build_status_filter(
            include_draft=include_draft,
            include_deprecated=include_deprecated,
            include_disabled=include_disabled,
        )
        if status_filter:
            tag_conditions.append(status_filter)

        query_filter: dict[str, Any] = {"$and": tag_conditions}
        if entity_types:
            query_filter["entity_type"] = {"$in": entity_types}

        cursor = collection.find(query_filter).limit(max_results * 5)
        results = await cursor.to_list(length=max_results * 5)

        logger.info(
            "Tag-only search for %s returned %d documents",
            tags,
            len(results),
        )

        # Format into grouped results using the lexical formatter
        # Assign relevance 1.0 since these are exact tag matches
        for doc in results:
            doc["text_boost"] = MAX_LEXICAL_BOOST
            doc["matching_tools"] = []
        return self._format_lexical_results(results, max_results)

    async def get_all_tags(self) -> list[str]:
        """Return a sorted list of all unique tags across all indexed entities."""
        collection = await self._get_collection()
        try:
            pipeline: list[dict[str, Any]] = [
                {"$match": {"tags": {"$exists": True, "$ne": []}}},
                {"$unwind": "$tags"},
                {"$group": {"_id": {"$toLower": "$tags"}, "original": {"$first": "$tags"}}},
                {"$sort": {"_id": 1}},
            ]
            cursor = collection.aggregate(pipeline)
            results = await cursor.to_list(length=500)
            return [doc["original"] for doc in results]
        except Exception as e:
            logger.error("Failed to retrieve tags: %s", e, exc_info=True)
            return []

    async def remove_entity(
        self,
        path: str,
    ) -> bool:
        """Remove entity from search index, with a server's tool documents.

        Returns:
            True if removal succeeded (including idempotent not-found).
            False if removal failed, so the caller retries before deleting the
            source record; tool documents left behind would keep a deleted
            server's tools in search.
        """
        collection = await self._get_collection()

        try:
            result = await collection.delete_one({"_id": path})
            if result.deleted_count > 0:
                logger.info(f"Removed entity '{path}' from search index")
            else:
                logger.warning(f"Entity '{path}' not found in search index")
        except Exception as e:
            logger.error(f"Failed to remove entity from search index: {e}", exc_info=True)
            return False
        # Any path may be a server; for other entities this deletes nothing.
        return await self._remove_tool_documents(path)

    async def find_missing_embeddings(self) -> dict[str, Any]:
        """Find documents in source collections that have no embedding indexed.

        Compares _id values across mcp_servers, mcp_agents, and agent_skills
        collections against the embeddings collection. A record stored with an
        empty vector (its embedding call failed) counts as missing, so a reindex
        driven by this list retries it. So does a server whose tools have no
        search documents, such as one indexed before tool documents existed.

        Returns:
            Dictionary with missing list, counts, and summary.
        """
        db = await get_documentdb_client()

        source_collections = [
            (get_collection_name("mcp_servers"), "mcp_server"),
            (get_collection_name("mcp_agents"), "a2a_agent"),
            (get_collection_name("agent_skills"), "skill"),
        ]

        embeddings_collection = await self._get_collection()
        indexed_cursor = embeddings_collection.find(HAS_VECTOR_FILTER, {"_id": 1})
        indexed_docs = await indexed_cursor.to_list(length=None)
        indexed_ids = {doc["_id"] for doc in indexed_docs}
        without_tool_documents: set[str] = set()
        if settings.search_tool_documents_enabled:
            without_tool_documents = set(await self._servers_without_tool_documents())

        missing = []
        total_source = 0

        for col_name, entity_type in source_collections:
            collection = db[col_name]
            cursor = collection.find(
                {},
                {"_id": 1, "server_name": 1, "name": 1, "is_enabled": 1},
            )
            source_docs = await cursor.to_list(length=None)
            total_source += len(source_docs)

            for doc in source_docs:
                doc_id = doc["_id"]
                if doc_id not in indexed_ids or doc_id in without_tool_documents:
                    name = doc.get("server_name") or doc.get("name") or doc_id
                    missing.append(
                        {
                            "path": doc_id,
                            "entity_type": entity_type,
                            "name": name,
                            "is_enabled": doc.get("is_enabled", True),
                        }
                    )

        missing.sort(key=lambda x: (x["entity_type"], x["path"]))

        return {
            "missing": missing,
            "total_missing": len(missing),
            "total_indexed": len(indexed_ids),
            "total_source": total_source,
        }

    async def find_stale_embeddings(self) -> dict[str, Any]:
        """Find embedding-index documents with no matching source registry record.

        Inverse of :meth:`find_missing_embeddings` — detects orphaned vectors
        left behind when delete-time cleanup failed (issue #1145).

        NOTE: This performs an unbounded full scan of the embeddings collection
        and all source collections. For very large registries, add pagination
        (follow-up) before running this in production on a hot path.

        Returns:
            Dictionary with stale list, counts, and summary.
        """
        db = await get_documentdb_client()

        source_collections = [
            (get_collection_name("mcp_servers"), "mcp_server"),
            (get_collection_name("mcp_agents"), "a2a_agent"),
            (get_collection_name("agent_skills"), "skill"),
            (get_collection_name("virtual_servers"), "virtual_server"),
        ]

        source_ids: set[str] = set()
        total_source = 0

        for col_name, _entity_type in source_collections:
            collection = db[col_name]
            cursor = collection.find({}, {"_id": 1})
            source_docs = await cursor.to_list(length=None)
            total_source += len(source_docs)
            source_ids.update(doc["_id"] for doc in source_docs)

        embeddings_collection = await self._get_collection()
        indexed_cursor = embeddings_collection.find(
            {},
            {"_id": 1, "entity_type": 1, "name": 1, "is_enabled": 1},
        )
        indexed_docs = await indexed_cursor.to_list(length=None)

        stale = []
        for doc in indexed_docs:
            doc_id = doc["_id"]
            if doc_id not in source_ids:
                stale.append(
                    {
                        "path": doc_id,
                        "entity_type": doc.get("entity_type", "unknown"),
                        "name": doc.get("name") or doc_id,
                        "is_enabled": doc.get("is_enabled", True),
                    }
                )

        stale.sort(key=lambda x: (x["entity_type"], x["path"]))

        return {
            "stale": stale,
            "total_stale": len(stale),
            "total_indexed": len(indexed_docs),
            "total_source": total_source,
        }

    async def remove_stale_embeddings(
        self,
        paths: list[str],
    ) -> dict[str, Any]:
        """Remove orphaned embedding documents by path.

        Deletes inline (not via ``remove_entity``) so the caller can see whether
        each path was actually removed or was a no-op. ``remove_entity`` returns
        True for a not-found path on purpose (delete flows must proceed when no
        embedding exists), which would otherwise mask a typo'd or already-clean
        path here as ``removed``. Distinguishing the two gives admins honest
        feedback during manual cleanup.

        Per-path ``status`` is one of:
          - ``removed``   - a stale embedding existed and was deleted
          - ``not_found`` - nothing to delete at this path (no-op)
          - ``failed``    - the delete raised an error

        Args:
            paths: Embedding index paths to remove (max 100).

        Returns:
            Dictionary with removed/not_found/failed counts and per-path details.
        """
        collection = await self._get_collection()
        details: list[dict[str, Any]] = []

        for path in paths:
            try:
                result = await collection.delete_one({"_id": path})
                if result.deleted_count > 0:
                    logger.info("Removed stale embedding '%s' from search index", path)
                    details.append({"path": path, "status": "removed", "error": None})
                else:
                    logger.warning("Stale embedding '%s' not found (no-op)", path)
                    details.append({"path": path, "status": "not_found", "error": None})
            except Exception as e:
                logger.error("Failed to remove stale embedding '%s': %s", path, e)
                details.append(
                    {
                        "path": path,
                        "status": "failed",
                        "error": "Failed to remove stale embedding",
                    }
                )

        removed_count = sum(1 for d in details if d["status"] == "removed")
        not_found_count = sum(1 for d in details if d["status"] == "not_found")
        failed_count = sum(1 for d in details if d["status"] == "failed")

        logger.info(
            "Stale embedding cleanup: %d removed, %d not_found, %d failed out of %d paths",
            removed_count,
            not_found_count,
            failed_count,
            len(paths),
        )

        return {
            "removed": removed_count,
            "not_found": not_found_count,
            "failed": failed_count,
            "total": len(paths),
            "details": details,
        }

    async def reindex_paths(
        self,
        paths: list[str],
    ) -> dict[str, Any]:
        """Re-index specific documents by reading from source and generating embeddings.

        For each path, finds the source document in the appropriate collection
        and calls the corresponding index method.

        Args:
            paths: List of document paths to re-index (max 100).

        Returns:
            Dictionary with success/failed counts and per-path details. A path whose
            entry was stored without an embedding counts as failed.
        """
        db = await get_documentdb_client()

        servers_col = db[get_collection_name("mcp_servers")]
        agents_col = db[get_collection_name("mcp_agents")]
        skills_col = db[get_collection_name("agent_skills")]

        details = []

        for path in paths:
            try:
                server_doc = await servers_col.find_one({"_id": path})
                if server_doc:
                    embedded = await self.index_server(
                        path,
                        server_doc,
                        is_enabled=server_doc.get("is_enabled", True),
                    )
                    details.append(_reindex_detail(path, "mcp_server", embedded))
                    continue

                agent_doc = await agents_col.find_one({"_id": path})
                if agent_doc:
                    agent_card = AgentCard(**agent_doc)
                    embedded = await self.index_agent(
                        path,
                        agent_card,
                        is_enabled=agent_doc.get("is_enabled", True),
                    )
                    details.append(_reindex_detail(path, "a2a_agent", embedded))
                    continue

                skill_doc = await skills_col.find_one({"_id": path})
                if skill_doc:
                    from ...schemas.skill_models import SkillCard

                    skill_card = SkillCard(**skill_doc)
                    embedded = await self.index_skill(
                        path,
                        skill_card,
                        is_enabled=skill_doc.get("is_enabled", True),
                    )
                    details.append(_reindex_detail(path, "skill", embedded))
                    continue

                details.append(
                    {
                        "path": path,
                        "entity_type": "unknown",
                        "status": "failed",
                        "error": "Not found in any source collection",
                    }
                )

            except Exception as e:
                logger.error(f"Failed to reindex '{path}': {e}", exc_info=True)
                details.append(
                    {
                        "path": path,
                        "entity_type": "unknown",
                        "status": "failed",
                        "error": "Failed to re-index document due to an internal error",
                    }
                )

        success_count = sum(1 for d in details if d["status"] == "success")
        failed_count = sum(1 for d in details if d["status"] == "failed")

        logger.info(
            "Reindex completed: %d success, %d failed out of %d paths",
            success_count,
            failed_count,
            len(paths),
        )

        return {
            "success": success_count,
            "failed": failed_count,
            "total": len(paths),
            "details": details,
        }

    async def _client_side_search(
        self,
        query: str,
        query_embedding: list[float],
        entity_types: list[str] | None = None,
        max_results: int = 10,
        include_draft: bool = False,
        include_deprecated: bool = False,
        include_disabled: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fallback search using client-side cosine similarity for MongoDB CE.

        This method is used when MongoDB doesn't support native vector search.
        It fetches all embeddings from the database and computes similarity locally.
        """
        collection = await self._get_collection()

        try:
            # Build query filter
            query_filter = {}
            if entity_types:
                # Drop "tool" the way the DocumentDB path does. Tools live inside
                # their parent server document rather than as standalone entities,
                # so matching entity_type="tool" can only return nothing. The two
                # paths disagreed on this before issue #1751: harmless while no
                # tool documents exist, a divergence the moment any do.
                #
                # An empty list here means the caller asked only for "tool", so
                # match nothing. Omitting the filter would search every type,
                # which is the opposite of what was requested.
                searchable_types = [t for t in entity_types if t != "tool"]
                query_filter["entity_type"] = {"$in": searchable_types}

            # Apply lifecycle status and enabled filter
            status_filter = _build_status_filter(
                include_draft=include_draft,
                include_deprecated=include_deprecated,
                include_disabled=include_disabled,
            )
            if status_filter:
                query_filter.update(status_filter)

            # Fetch all embeddings from MongoDB
            cursor = collection.find(
                query_filter,
                {
                    "_id": 1,
                    "path": 1,
                    "entity_type": 1,
                    "name": 1,
                    "description": 1,
                    "tags": 1,
                    "tools": 1,
                    "metadata": 1,
                    "metadata_text": 1,
                    "is_enabled": 1,
                    "status": 1,
                    "visibility": 1,
                    "owner": 1,
                    "allowed_groups": 1,
                    "indexed_at": 1,
                    "embedding": 1,
                },
            )

            all_docs = await cursor.to_list(length=None)
            docs_with_embeddings = sum(1 for d in all_docs if d.get("embedding"))
            logger.info(
                "Client-side search: Retrieved %d documents (%d with embeddings)",
                len(all_docs),
                docs_with_embeddings,
            )

            # Tokenize query for keyword matching
            query_tokens, exact_pattern = _apply_exact_terms(query, _tokenize_query(query))
            logger.debug("Client-side search tokenized query into %d tokens", len(query_tokens))

            # Score each document on BOTH axes independently for RRF
            vector_scored: list[tuple[dict, float]] = []
            keyword_scored: list[tuple[dict, float]] = []

            for doc in all_docs:
                # --- Vector score (only for docs with embeddings) ---
                embedding = doc.get("embedding", [])
                if embedding:
                    vector_score = cosine_similarity(query_embedding, embedding)
                    vector_scored.append((doc, vector_score))

                # --- Keyword text_boost (all docs participate) ---
                text_boost = 0.0
                name = doc.get("name", "")
                description = doc.get("description", "")
                tags = doc.get("tags", [])
                tools = doc.get("tools", [])
                matching_tools = []

                path = doc.get("path", "")
                server_name_matched = False
                if path and _tokens_match_text(query_tokens, path):
                    text_boost += 5.0
                    server_name_matched = True
                if name and _tokens_match_text(query_tokens, name):
                    text_boost += 3.0
                    server_name_matched = True
                if description and _tokens_match_text(query_tokens, description):
                    text_boost += 2.0
                if tags and any(_tokens_match_text(query_tokens, tag) for tag in tags):
                    text_boost += 1.5

                metadata_text = doc.get("metadata_text", "")
                if metadata_text and _tokens_match_text(query_tokens, metadata_text):
                    text_boost += 1.0

                for tool in tools:
                    tool_name = tool.get("name", "")
                    tool_desc = tool.get("description") or ""
                    tool_score = _score_tool_relevance(tool_name, tool_desc, query_tokens)

                    if tool_score > 0:
                        text_boost += 1.0
                        matching_tools.append(
                            {
                                "tool_name": tool_name,
                                "description": tool_desc,
                                "relevance_score": tool_score,
                                "match_context": tool_desc or f"Tool: {tool_name}",
                            }
                        )

                doc["_matching_tools"] = matching_tools
                doc["text_boost"] = text_boost
                if exact_pattern is not None:
                    doc["exact_match"] = _is_exact_match(doc, exact_pattern)

                if text_boost > 0:
                    keyword_scored.append((doc, text_boost))

            # Sort each list independently (best first)
            vector_scored.sort(key=lambda x: x[1], reverse=True)
            keyword_scored.sort(key=lambda x: x[1], reverse=True)

            if settings.search_fusion_method == "rrf":
                logger.info(
                    "RRF inputs: %d vector-ranked docs, %d keyword-ranked docs",
                    len(vector_scored),
                    len(keyword_scored),
                )
                vector_ranked_docs = [doc for doc, _ in vector_scored]
                keyword_ranked_docs = [doc for doc, _ in keyword_scored]
                scored_tuples = _reciprocal_rank_fusion(vector_ranked_docs, keyword_ranked_docs)
                for doc, rrf_score in scored_tuples[:10]:
                    logger.info(
                        "RRF score for '%s' (type=%s): %.6f, text_boost=%.1f",
                        doc.get("name"),
                        doc.get("entity_type"),
                        rrf_score,
                        doc.get("text_boost", 0.0),
                    )
            else:
                scored_tuples = []
                for doc, vector_score in vector_scored:
                    text_boost = doc.get("text_boost", 0.0)
                    normalized_vector_score = (vector_score + 1.0) / 2.0
                    text_boost_contribution = text_boost * 0.1
                    relevance_score = max(
                        0.0, min(1.0, normalized_vector_score + text_boost_contribution)
                    )
                    scored_tuples.append((doc, relevance_score))
                for doc, text_boost in keyword_scored:
                    doc_id = doc.get("_id") or doc.get("path")
                    if not any((d.get("_id") or d.get("path")) == doc_id for d, _ in scored_tuples):
                        relevance_score = min(1.0, text_boost * 0.1)
                        scored_tuples.append((doc, relevance_score))
                scored_tuples.sort(key=lambda x: x[1], reverse=True)

            if exact_pattern is not None:
                scored_tuples = _promote_exact_matches(scored_tuples)
                _log_exact_promotion("Client-side", scored_tuples)

            selected = _distribute_results(scored_tuples, max_results)

            if settings.search_fusion_method == "rrf":
                selected = _normalize_scores(selected, max_results)

            # Format results to match the API contract
            grouped_results: dict[str, list[dict[str, Any]]] = {
                "servers": [],
                "tools": [],
                "agents": [],
                "skills": [],
                "virtual_servers": [],
                "custom": [],
            }

            tool_count = 0
            tool_limit = _tool_extraction_limit(max_results)
            tool_results = (
                await self._client_side_search_tools(
                    query_embedding, query_tokens, tool_limit, status_filter
                )
                if await self._uses_tool_documents(entity_types)
                else None
            )

            for doc, relevance_score in selected:
                entity_type = doc.get("entity_type")

                if entity_type == "mcp_server":
                    matching_tools = doc.get("_matching_tools", [])
                    server_metadata = doc.get("metadata", {})

                    result_entry = {
                        "entity_type": "mcp_server",
                        "path": doc.get("path"),
                        "server_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "num_tools": server_metadata.get("num_tools", 0),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "matching_tools": matching_tools,
                        "proxy_pass_url": server_metadata.get("proxy_pass_url"),
                        "mcp_endpoint": server_metadata.get("mcp_endpoint"),
                        "sse_endpoint": server_metadata.get("sse_endpoint"),
                        "supported_transports": server_metadata.get("supported_transports", []),
                        "deployment": server_metadata.get("deployment", "remote"),
                        "local_runtime": server_metadata.get("local_runtime"),
                    }
                    grouped_results["servers"].append(result_entry)

                    # Also add matching tools to the top-level tools array
                    original_tools = doc.get("tools", [])
                    _attach_ui_resource_uris(matching_tools, original_tools)
                    _attach_tool_annotations(matching_tools, original_tools)
                    tool_schema_map = {
                        t.get("name", ""): t.get("inputSchema", {}) for t in original_tools
                    }

                    server_path = doc.get("path", "")
                    server_name = doc.get("name", "")
                    # Tools ranked by their own documents replace the lifted ones.
                    lifted_tools = matching_tools if tool_results is None else []
                    for tool in lifted_tools:
                        if tool_count >= tool_limit:
                            break
                        tool_name = tool.get("tool_name", "")
                        grouped_results["tools"].append(
                            {
                                "entity_type": "tool",
                                "server_path": server_path,
                                "server_name": server_name,
                                "tool_name": tool_name,
                                "description": tool.get("description", ""),
                                "inputSchema": tool_schema_map.get(tool_name, {}),
                                "ui_resource_uri": tool.get("ui_resource_uri"),
                                "annotations": tool.get("annotations"),
                                "relevance_score": tool["relevance_score"],
                                "match_context": tool.get("match_context", ""),
                            }
                        )
                        tool_count += 1

                elif entity_type == "a2a_agent":
                    metadata = doc.get("metadata", {})
                    result_entry = {
                        "entity_type": "a2a_agent",
                        "path": doc.get("path"),
                        "agent_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "skills": metadata.get("skills", []),
                        "visibility": metadata.get("visibility", "public"),
                        "trust_level": metadata.get("trust_level"),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "agent_card": metadata.get("agent_card", {}),
                    }
                    grouped_results["agents"].append(result_entry)

                elif entity_type == "mcp_tool":
                    result_entry = {
                        "entity_type": "mcp_tool",
                        "path": doc.get("path"),
                        "tool_name": doc.get("name"),
                        "description": doc.get("description"),
                        "inputSchema": doc.get("inputSchema", {}),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                    }
                    grouped_results["tools"].append(result_entry)

                elif entity_type == "skill":
                    grouped_results["skills"].append(_format_skill_result(doc, relevance_score))

                elif entity_type == "virtual_server":
                    metadata = doc.get("metadata", {})
                    matching_tools = doc.get("_matching_tools", [])
                    result_entry = {
                        "entity_type": "virtual_server",
                        "path": doc.get("path"),
                        "server_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "num_tools": metadata.get("num_tools", 0),
                        "backend_count": metadata.get("backend_count", 0),
                        "backend_paths": metadata.get("backend_paths", []),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "matching_tools": matching_tools,
                    }
                    grouped_results["virtual_servers"].append(result_entry)

                else:
                    grouped_results["custom"].append(_format_custom_result(doc, relevance_score))

            if tool_results is not None:
                grouped_results["tools"] = tool_results

            _attach_similarity_scores(grouped_results, selected, query_embedding)

            logger.info(
                "Client-side search returned "
                "%d servers, %d tools, %d agents, %d skills, "
                "%d virtual_servers, %d custom from %d total documents (max_results=%d)",
                len(grouped_results["servers"]),
                len(grouped_results["tools"]),
                len(grouped_results["agents"]),
                len(grouped_results["skills"]),
                len(grouped_results["virtual_servers"]),
                len(grouped_results["custom"]),
                len(all_docs),
                max_results,
            )

            return grouped_results

        except Exception as e:
            logger.error(f"Failed to perform client-side search: {e}", exc_info=True)
            return {
                "servers": [],
                "tools": [],
                "agents": [],
                "skills": [],
                "virtual_servers": [],
                "custom": [],
            }

    async def _lexical_only_search(
        self,
        query: str,
        entity_types: list[str] | None = None,
        max_results: int = 10,
        include_draft: bool = False,
        include_deprecated: bool = False,
        include_disabled: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fallback search using keyword matching only (no embeddings).

        Used when the embedding model fails to load. Scores results purely
        by keyword matches against name, path, description, tags, and tools.

        Args:
            query: The search query string
            entity_types: Optional list of entity types to filter
            max_results: Maximum number of results to return
            include_draft: If True, include draft assets in results
            include_deprecated: If True, include deprecated assets in results
            include_disabled: If True, include disabled assets in results

        Returns:
            Grouped search results dict with servers, tools, agents lists
        """
        collection = await self._get_collection()
        query_tokens, exact_pattern = _apply_exact_terms(query, _tokenize_query(query))

        if not query_tokens:
            logger.info("Lexical search: no valid tokens in query, returning no results")
            return {
                "servers": [],
                "tools": [],
                "agents": [],
                "skills": [],
                "virtual_servers": [],
                "custom": [],
            }

        escaped_tokens = [re.escape(token) for token in query_tokens]
        token_regex = "|".join(escaped_tokens)

        keyword_match_filter = _build_keyword_match_filter(
            token_regex=token_regex,
            entity_types=entity_types,
        )

        text_boost_stage = _build_text_boost_stage(token_regex)

        pipeline: list[dict[str, Any]] = [
            {"$match": keyword_match_filter},
        ]

        # Apply lifecycle status and enabled filter
        status_filter = _build_status_filter(
            include_draft=include_draft,
            include_deprecated=include_deprecated,
            include_disabled=include_disabled,
        )
        if status_filter:
            pipeline.append({"$match": status_filter})

        if exact_pattern is not None:
            # Exact matches first, so the limit below can never cut them (issue #2184).
            pipeline.extend(
                [
                    text_boost_stage,
                    _build_exact_match_stage(exact_pattern.pattern),
                    {"$sort": {"exact_match": -1, "text_boost": -1}},
                    {"$limit": max(max_results * 3, 50)},
                ]
            )
        else:
            pipeline.extend(
                [
                    text_boost_stage,
                    {"$sort": {"text_boost": -1}},
                    {"$limit": max(max_results * 3, 50)},
                ]
            )

        cursor = collection.aggregate(pipeline)
        results = await cursor.to_list(length=max(max_results * 3, 50))

        # Grade the tools the aggregation $filter selected (issue #1752). Without this
        # the lexical-only path would report every keyword-matched tool at 1.0.
        for doc in results:
            if doc.get("matching_tools"):
                doc["matching_tools"] = _grade_matching_tools(
                    doc["matching_tools"],
                    query_tokens,
                    doc.get("name") or "",
                )

        grouped_results = self._format_lexical_results(results, max_results)

        logger.info(
            "Lexical-only search returned %d servers, %d tools, %d agents",
            len(grouped_results["servers"]),
            len(grouped_results["tools"]),
            len(grouped_results["agents"]),
        )

        return grouped_results

    def _format_lexical_results(
        self,
        results: list[dict],
        max_results: int = 10,
    ) -> dict[str, list[dict[str, Any]]]:
        """Format lexical search results into grouped response.

        Uses fixed-denominator normalization for relevance scoring.
        Applies global ranking with competitive soft caps via _distribute_results().

        Args:
            results: Raw MongoDB documents with text_boost field
            max_results: Maximum number of results to return

        Returns:
            Grouped search results dict with servers, tools, agents lists
        """
        # Score results and sort by relevance before distributing
        scored_tuples: list[tuple[dict, float]] = []
        for doc in results:
            text_boost = doc.get("text_boost", 0.0)
            relevance_score = min(1.0, text_boost / MAX_LEXICAL_BOOST)
            scored_tuples.append((doc, relevance_score))

        scored_tuples.sort(key=lambda x: x[1], reverse=True)

        # exact_match is set only when the query had a joined term (issue #2184);
        # without one this leaves the list as it is.
        if any(doc.get("exact_match") for doc, _ in scored_tuples):
            scored_tuples = _promote_exact_matches(scored_tuples)
            _log_exact_promotion("Lexical", scored_tuples)
        selected = _distribute_results(scored_tuples, max_results)

        # Group selected results by entity type
        grouped_results: dict[str, list[dict[str, Any]]] = {
            "servers": [],
            "tools": [],
            "agents": [],
            "skills": [],
            "virtual_servers": [],
            "custom": [],
        }
        tool_count = 0
        tool_limit = _tool_extraction_limit(max_results)

        for doc, relevance_score in selected:
            entity_type = doc.get("entity_type")

            if entity_type == "mcp_server":
                matching_tools = doc.get("matching_tools", [])
                server_metadata = doc.get("metadata", {})
                result_entry = {
                    "entity_type": "mcp_server",
                    "path": doc.get("path"),
                    "server_name": doc.get("name"),
                    "description": doc.get("description"),
                    "tags": doc.get("tags", []),
                    "num_tools": server_metadata.get("num_tools", 0),
                    "is_enabled": doc.get("is_enabled", False),
                    "relevance_score": relevance_score,
                    "match_context": doc.get("description"),
                    "matching_tools": matching_tools,
                    "proxy_pass_url": server_metadata.get("proxy_pass_url"),
                    "mcp_endpoint": server_metadata.get("mcp_endpoint"),
                    "sse_endpoint": server_metadata.get("sse_endpoint"),
                    "supported_transports": server_metadata.get("supported_transports", []),
                }
                grouped_results["servers"].append(result_entry)

                # Add matching tools to top-level tools array
                original_tools = doc.get("tools", [])
                _attach_ui_resource_uris(matching_tools, original_tools)
                _attach_tool_annotations(matching_tools, original_tools)
                tool_schema_map = {
                    t.get("name", ""): t.get("inputSchema", {}) for t in original_tools
                }
                server_path = doc.get("path", "")
                server_name = doc.get("name", "")
                for tool in matching_tools:
                    if tool_count >= tool_limit:
                        break
                    tool_name = tool.get("tool_name", "")
                    grouped_results["tools"].append(
                        {
                            "entity_type": "tool",
                            "server_path": server_path,
                            "server_name": server_name,
                            "tool_name": tool_name,
                            "description": tool.get("description", ""),
                            "inputSchema": tool_schema_map.get(tool_name, {}),
                            "ui_resource_uri": tool.get("ui_resource_uri"),
                            "annotations": tool.get("annotations"),
                            "relevance_score": tool["relevance_score"],
                            "match_context": tool.get("match_context", ""),
                        }
                    )
                    tool_count += 1

            elif entity_type == "a2a_agent":
                metadata = doc.get("metadata", {})
                result_entry = {
                    "entity_type": "a2a_agent",
                    "path": doc.get("path"),
                    "agent_name": doc.get("name"),
                    "description": doc.get("description"),
                    "tags": doc.get("tags", []),
                    "skills": metadata.get("skills", []),
                    "visibility": metadata.get("visibility", "public"),
                    "trust_level": metadata.get("trust_level"),
                    "is_enabled": doc.get("is_enabled", False),
                    "relevance_score": relevance_score,
                    "match_context": doc.get("description"),
                    "agent_card": metadata.get("agent_card", {}),
                }
                grouped_results["agents"].append(result_entry)

            elif entity_type == "mcp_tool":
                result_entry = {
                    "entity_type": "mcp_tool",
                    "path": doc.get("path"),
                    "tool_name": doc.get("name"),
                    "description": doc.get("description"),
                    "inputSchema": doc.get("inputSchema", {}),
                    "relevance_score": relevance_score,
                    "match_context": doc.get("description"),
                }
                grouped_results["tools"].append(result_entry)

            elif entity_type == "skill":
                grouped_results["skills"].append(_format_skill_result(doc, relevance_score))

            elif entity_type == "virtual_server":
                metadata = doc.get("metadata", {})
                matching_tools = doc.get("matching_tools", [])
                result_entry = {
                    "entity_type": "virtual_server",
                    "path": doc.get("path"),
                    "server_name": doc.get("name"),
                    "description": doc.get("description"),
                    "tags": doc.get("tags", []),
                    "num_tools": metadata.get("num_tools", 0),
                    "backend_count": metadata.get("backend_count", 0),
                    "backend_paths": metadata.get("backend_paths", []),
                    "is_enabled": doc.get("is_enabled", False),
                    "relevance_score": relevance_score,
                    "match_context": doc.get("description"),
                    "matching_tools": matching_tools,
                }
                grouped_results["virtual_servers"].append(result_entry)

            else:
                grouped_results["custom"].append(_format_custom_result(doc, relevance_score))

        return grouped_results

    async def _default_search_scope(self) -> list[str]:
        """Default entity types for unscoped search.

        Built at query time so newly defined custom types appear in the
        "search everything" results. Custom type names come from the shared
        in-memory descriptor cache (never a per-query Mongo read); a stale
        cache only delays a brand-new type by the cache TTL.
        """
        scope = ["mcp_server", "a2a_agent", "skill", "virtual_server"]
        if not settings.custom_entity_types_enabled:
            return scope
        try:
            from typing import cast

            from ..factory import get_custom_type_repository
            from .custom_type_repository import DocumentDBCustomTypeRepository

            type_repo = cast(DocumentDBCustomTypeRepository, get_custom_type_repository())
            descriptors = await type_repo.cache.list_descriptors()
            scope.extend(d.name for d in descriptors)
        except Exception as e:
            logger.warning(f"Could not append custom types to search scope: {e}")
        return scope

    async def search(
        self,
        query: str,
        entity_types: list[str] | None = None,
        max_results: int = 10,
        include_draft: bool = False,
        include_deprecated: bool = False,
        include_disabled: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Perform hybrid search (text + vector).

        Note: DocumentDB vector search returns results sorted by similarity
        but does NOT support $meta operators for score retrieval.
        We apply text-based boosting as a secondary ranking factor.
        """
        collection = await self._get_collection()

        # The single place a query string can reach the logs from this repository.
        # search() is the entry point for all three paths (hybrid, client-side,
        # lexical-only), so one guarded line covers them all (issue #1752).
        if settings.search_log_query_text:
            logger.info("Search query text: %s", query)

        try:
            # Try to get embedding; fall back to lexical-only search if
            # unavailable. _embed_texts() honors and updates the
            # _embedding_unavailable latch for us.
            vectors = await self._embed_texts([query], context="hybrid search query")
            query_embedding = vectors[0] if vectors else None

            if query_embedding is None:
                return await self._lexical_only_search(
                    query,
                    entity_types,
                    max_results,
                    include_draft=include_draft,
                    include_deprecated=include_deprecated,
                    include_disabled=include_disabled,
                )

            # One global vector search, not one per entity type (issue #1751).
            #
            # The per-type loop was added to stop servers crowding out agents and
            # skills (#1160), but it could not work: $search selects the nearest k
            # documents before any $match runs, so every pipeline ran the same
            # global search and only differed in which type it kept afterwards.
            # Measured on DocumentDB, the union of all per-type pipelines was
            # exactly k, never k-per-type, so five round trips bought no recall.
            #
            # Instead: one query, then filter and distribute in Python. This also
            # restores the contract _reciprocal_rank_fusion() documents, since a
            # single query returns one list ordered by similarity rather than
            # blocks grouped by entity type.
            # efSearch is the HNSW traversal queue: an independent quality dial,
            # set to an absolute ceiling. k is what the caller asked for, scaled.
            ef_search = settings.vector_search_ef_search

            # Over-request, because the filters below run after the search and k is
            # spent before they do.
            #
            # Clamped to half the queue rather than all of it. HNSW cannot return
            # more candidates than the queue holds, and a queue exactly the size of
            # the result set leaves the traversal no room to explore past what it
            # has already committed to returning, which costs recall at the tail of
            # k. Half keeps that headroom. The clamp only binds above
            # max_results=25 at the default multiplier.
            #
            # Measured on DocumentDB with efSearch pinned at 1000, vector-stage
            # latency tracks k rather than efSearch: k=20 took 52ms, k=200 took
            # 61ms, k=1000 took 155ms. So the cost is materialising documents (each
            # carries a 384-float embedding), not graph traversal. Sizing efSearch
            # down for small k was tried and reverted; it targets the wrong term.
            k_candidates = min(
                max_results * settings.vector_search_overrequest,
                max(1, ef_search // 2),
            )

            status_filter = _build_status_filter(
                include_draft=include_draft,
                include_deprecated=include_deprecated,
                include_disabled=include_disabled,
            )

            # Tokenize query and create a regex pattern for keyword matching.
            # Tokens are always regex-escaped so query metacharacters are treated as
            # literals. If tokenization yields nothing (e.g. the query is all stopwords
            # or punctuation), we DO NOT fall back to the raw query as a regex pattern:
            # that would allow NoSQL regex injection / ReDoS. Instead the keyword-boost
            # and keyword-merge stages are skipped and results come from vector search
            # alone (fail-safe: no unbounded/attacker-controlled pattern reaches Mongo).
            query_tokens, exact_pattern = _apply_exact_terms(query, _tokenize_query(query))
            escaped_tokens = [re.escape(token) for token in query_tokens]
            has_keyword_tokens = bool(escaped_tokens)
            token_regex = "|".join(escaped_tokens)
            # Token count and stage flag only. The tokens are the query minus
            # stopwords, and the regex is the tokens joined, so logging either would
            # leak what the user typed (issue #1752).
            logger.info(
                "Hybrid search tokenized query into %d tokens (keyword stage: %s)",
                len(query_tokens),
                "enabled" if has_keyword_tokens else "skipped",
            )

            text_boost_stage = _build_text_boost_stage(token_regex) if has_keyword_tokens else None

            default_scope = await self._default_search_scope()
            search_types = [t for t in (entity_types or default_scope) if t != "tool"]
            wants_tools = await self._uses_tool_documents(entity_types)

            # Nothing searchable (for example entity_types=["tool"] with tool
            # documents switched off). Skip the vector search rather than paying
            # for an ANN traversal whose $match can only reject everything.
            if not search_types and not wants_tools:
                logger.info("No searchable entity types after filtering; skipping vector search")
                return await self._lexical_only_search(
                    query,
                    entity_types,
                    max_results,
                    include_draft=include_draft,
                    include_deprecated=include_deprecated,
                    include_disabled=include_disabled,
                )

            pipeline: list[dict[str, Any]] = [
                {
                    "$search": {
                        "vectorSearch": {
                            "vector": query_embedding,
                            "path": "embedding",
                            "similarity": "cosine",
                            "k": k_candidates,
                            "efSearch": ef_search,
                        }
                    }
                },
                # Post-filters. $search has no filter option on DocumentDB, so
                # these cannot move inside the search; k above absorbs the loss.
                {"$match": {"entity_type": {"$in": search_types}}},
            ]
            if status_filter:
                pipeline.append({"$match": status_filter})
            if text_boost_stage is not None:
                pipeline.append(text_boost_stage)

            # Run the vector and keyword queries concurrently (issue #1751). The
            # keyword query does not depend on the vector results; only the merge
            # further down does. Awaiting them in sequence wasted whichever of the
            # two was smaller, and the reporter named this as the last serialized
            # round trip.
            #
            # NOTE: DocumentDB does not support $unionWith, so the keyword pass is a
            # separate query merged in Python rather than another pipeline stage.
            async def _run_keyword_query() -> list[dict[str, Any]]:
                # Skip the keyword pass entirely when there are no escaped tokens,
                # so no attacker-controlled regex pattern is ever handed to Mongo.
                if not has_keyword_tokens:
                    return []
                keyword_match_filter = _build_keyword_match_filter(
                    token_regex=token_regex,
                    entity_types=entity_types,
                )
                keyword_limit = max(max_results, 10)
                keyword_cursor = collection.find(keyword_match_filter).limit(keyword_limit)
                return await keyword_cursor.to_list(length=keyword_limit)

            async def _run_exact_query() -> list[dict[str, Any]]:
                # Issue #2184: fetch the documents that hold the query's joined term
                # in an identifier field, so the named asset is a candidate even
                # when the keyword query's limit above leaves it out. A separate
                # query, so the keyword candidates stay exactly as before.
                if exact_pattern is None:
                    return []
                conditions = [
                    _build_keyword_match_filter(token_regex=token_regex, entity_types=entity_types),
                    _build_exact_match_filter(exact_pattern.pattern),
                ]
                if status_filter:
                    conditions.append(status_filter)
                exact_limit = max(max_results, 10)
                exact_cursor = collection.find({"$and": conditions}).limit(exact_limit)
                return await exact_cursor.to_list(length=exact_limit)

            if search_types:
                results, keyword_results, exact_results = await asyncio.gather(
                    collection.aggregate(pipeline).to_list(length=k_candidates),
                    _run_keyword_query(),
                    _run_exact_query(),
                )
            else:
                # Only tools were asked for; they come from their own collection.
                results, keyword_results, exact_results = [], [], []
            result_ids: set[str] = {doc.get("_id") for doc in results}

            # Tools ranked by their own documents, or None to lift them out of
            # server hits. Run after the main query rather than beside it: on a
            # backend without vector search that query has already raised, and
            # the client-side fallback ranks tool documents itself.
            tool_results = (
                await self._vector_search_tools(
                    query_embedding,
                    query_tokens,
                    _tool_extraction_limit(max_results),
                    status_filter,
                )
                if wants_tools
                else None
            )

            # Survivors versus the requested candidates. A low ratio means the
            # post-filters ate the search budget and recall is being lost before
            # ranking even starts, which is invisible without this line.
            doc_count = await self._cached_doc_count()
            logger.info(
                "Vector search: %d of %d requested candidates survived filtering "
                "(efSearch=%d, corpus=%d, coverage=%.1f%%, types=%s)",
                len(results),
                k_candidates,
                ef_search,
                doc_count,
                (100.0 * k_candidates / doc_count) if doc_count else 0.0,
                search_types,
            )
            if (
                search_types
                and doc_count
                and k_candidates < doc_count * 0.5
                and len(results) < max_results
            ):
                logger.warning(
                    "Vector search returned %d candidates for max_results=%d while "
                    "k=%d covers only %.1f%% of %d documents. Post-filters are "
                    "discarding most of the candidate pool. Raise "
                    "VECTOR_SEARCH_OVERREQUEST or reduce the share of "
                    "disabled/draft assets.",
                    len(results),
                    max_results,
                    k_candidates,
                    100.0 * k_candidates / doc_count,
                    doc_count,
                )

            logger.info(
                "Keyword search found %d candidates",
                len(keyword_results),
            )
            for i, kw_doc in enumerate(keyword_results):
                already_in = kw_doc.get("_id") in {doc.get("_id") for doc in results}
                logger.info(
                    "  Keyword candidate [%d]: name='%s', type=%s, path='%s', already_in_vector=%s",
                    i,
                    kw_doc.get("name"),
                    kw_doc.get("entity_type"),
                    kw_doc.get("path"),
                    already_in,
                )

            # Merge keyword results with vector results, avoiding duplicates
            # Calculate text_boost and matching_tools for keyword results since they
            # didn't go through the aggregation pipeline
            keyword_added_count = 0
            for kw_doc in keyword_results:
                if kw_doc.get("_id") not in result_ids:
                    _score_keyword_merge_doc(kw_doc, query_tokens)
                    kw_text_boost = kw_doc["text_boost"]

                    results.append(kw_doc)
                    result_ids.add(kw_doc.get("_id"))
                    keyword_added_count += 1
                    logger.info(
                        "Keyword merge added '%s' (type=%s, text_boost=%.1f)",
                        kw_doc.get("name"),
                        kw_doc.get("entity_type"),
                        kw_text_boost,
                    )

            logger.info(
                "After keyword merge: %d total results (%d added from keyword search)",
                len(results),
                keyword_added_count,
            )

            # Combine vector and keyword signals using configured fusion method
            vector_ranked_docs = list(results)
            # Flag exact matches on vector candidates and keyword-merge docs alike
            # (issue #2184). Exact matches the other queries did not return are
            # kept out of fusion and added after it, so every other candidate's
            # rank and fused score stay as they were; the promotion step reorders.
            exact_only_docs: list[dict[str, Any]] = []
            if exact_pattern is not None:
                for doc in results:
                    doc["exact_match"] = _is_exact_match(doc, exact_pattern)
                for exact_doc in exact_results:
                    if exact_doc.get("_id") in result_ids:
                        continue
                    _score_keyword_merge_doc(exact_doc, query_tokens)
                    exact_doc["exact_match"] = True
                    exact_only_docs.append(exact_doc)
                    result_ids.add(exact_doc.get("_id"))
            keyword_ranked_docs = sorted(
                [doc for doc in results if doc.get("text_boost", 0.0) > 0],
                key=lambda d: d.get("text_boost", 0.0),
                reverse=True,
            )

            if settings.search_fusion_method == "rrf":
                scored_results = _reciprocal_rank_fusion(vector_ranked_docs, keyword_ranked_docs)
                for doc, rrf_score in scored_results[:10]:
                    logger.info(
                        "RRF score for '%s' (type=%s): %.6f, text_boost=%.1f",
                        doc.get("name"),
                        doc.get("entity_type"),
                        rrf_score,
                        doc.get("text_boost", 0.0),
                    )
            else:
                scored_results = []
                for doc in results:
                    doc_embedding = doc.get("embedding", [])
                    vector_score = cosine_similarity(query_embedding, doc_embedding)
                    text_boost = doc.get("text_boost", 0.0)
                    normalized_vector_score = (vector_score + 1.0) / 2.0
                    text_boost_contribution = text_boost * 0.1
                    relevance_score = max(
                        0.0, min(1.0, normalized_vector_score + text_boost_contribution)
                    )
                    scored_results.append((doc, relevance_score))
                scored_results.sort(key=lambda x: x[1], reverse=True)

            if exact_pattern is not None:
                scored_results.extend((doc, 0.0) for doc in exact_only_docs)
                scored_results = _promote_exact_matches(scored_results)
                _log_exact_promotion("Hybrid", scored_results)

            selected_results = _distribute_results(scored_results, max_results)

            if settings.search_fusion_method == "rrf":
                selected_results = _normalize_scores(selected_results, max_results)

            # Grade the tools the aggregation $filter selected (issue #1752). Docs added
            # by the keyword merge above are already graded by the same scorer with the
            # same tokens, so regrading them changes nothing.
            for doc, _score in selected_results:
                if doc.get("matching_tools"):
                    doc["matching_tools"] = _grade_matching_tools(
                        doc["matching_tools"],
                        query_tokens,
                        doc.get("name") or "",
                    )

            # Group selected results by entity type for the response
            grouped_results: dict[str, list[dict[str, Any]]] = {
                "servers": [],
                "tools": [],
                "agents": [],
                "skills": [],
                "virtual_servers": [],
                "custom": [],
            }
            tool_count = 0
            tool_limit = _tool_extraction_limit(max_results)

            for doc, relevance_score in selected_results:
                entity_type = doc.get("entity_type")

                if entity_type == "mcp_server":
                    matching_tools = doc.get("matching_tools", [])
                    server_metadata = doc.get("metadata", {})
                    result_entry = {
                        "entity_type": "mcp_server",
                        "path": doc.get("path"),
                        "server_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "num_tools": server_metadata.get("num_tools", 0),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "matching_tools": matching_tools,
                        "sync_metadata": server_metadata.get("sync_metadata"),
                        "proxy_pass_url": server_metadata.get("proxy_pass_url"),
                        "mcp_endpoint": server_metadata.get("mcp_endpoint"),
                        "sse_endpoint": server_metadata.get("sse_endpoint"),
                        "supported_transports": server_metadata.get("supported_transports", []),
                        "deployment": server_metadata.get("deployment", "remote"),
                        "local_runtime": server_metadata.get("local_runtime"),
                    }
                    grouped_results["servers"].append(result_entry)

                    # Also add matching tools to the top-level tools array
                    original_tools = doc.get("tools", [])
                    _attach_ui_resource_uris(matching_tools, original_tools)
                    _attach_tool_annotations(matching_tools, original_tools)
                    tool_schema_map = {
                        t.get("name", ""): t.get("inputSchema", {}) for t in original_tools
                    }

                    server_path = doc.get("path", "")
                    server_name = doc.get("name", "")
                    # Tools ranked by their own documents replace the lifted ones.
                    lifted_tools = matching_tools if tool_results is None else []
                    for tool in lifted_tools:
                        if tool_count >= tool_limit:
                            break
                        tool_name = tool.get("tool_name", "")
                        grouped_results["tools"].append(
                            {
                                "entity_type": "tool",
                                "server_path": server_path,
                                "server_name": server_name,
                                "tool_name": tool_name,
                                "description": tool.get("description", ""),
                                "inputSchema": tool_schema_map.get(tool_name, {}),
                                "ui_resource_uri": tool.get("ui_resource_uri"),
                                "annotations": tool.get("annotations"),
                                "relevance_score": tool["relevance_score"],
                                "match_context": tool.get("match_context", ""),
                            }
                        )
                        tool_count += 1

                elif entity_type == "a2a_agent":
                    metadata = doc.get("metadata", {})
                    result_entry = {
                        "entity_type": "a2a_agent",
                        "path": doc.get("path"),
                        "agent_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "skills": metadata.get("skills", []),
                        "visibility": metadata.get("visibility", "public"),
                        "trust_level": metadata.get("trust_level"),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "agent_card": metadata.get("agent_card", {}),
                        "sync_metadata": metadata.get("sync_metadata"),
                    }
                    grouped_results["agents"].append(result_entry)

                elif entity_type == "mcp_tool":
                    result_entry = {
                        "entity_type": "mcp_tool",
                        "path": doc.get("path"),
                        "tool_name": doc.get("name"),
                        "description": doc.get("description"),
                        "inputSchema": doc.get("inputSchema", {}),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                    }
                    grouped_results["tools"].append(result_entry)

                elif entity_type == "skill":
                    grouped_results["skills"].append(_format_skill_result(doc, relevance_score))

                elif entity_type == "virtual_server":
                    metadata = doc.get("metadata", {})
                    matching_tools = doc.get("matching_tools", [])
                    result_entry = {
                        "entity_type": "virtual_server",
                        "path": doc.get("path"),
                        "server_name": doc.get("name"),
                        "description": doc.get("description"),
                        "tags": doc.get("tags", []),
                        "num_tools": metadata.get("num_tools", 0),
                        "backend_count": metadata.get("backend_count", 0),
                        "backend_paths": metadata.get("backend_paths", []),
                        "is_enabled": doc.get("is_enabled", False),
                        "relevance_score": relevance_score,
                        "match_context": doc.get("description"),
                        "matching_tools": matching_tools,
                    }
                    grouped_results["virtual_servers"].append(result_entry)

                else:
                    # Custom entity types (admin-defined). Generic envelope —
                    # the schema-driven UI renders attributes from the descriptor.
                    grouped_results["custom"].append(_format_custom_result(doc, relevance_score))

            if tool_results is not None:
                grouped_results["tools"] = tool_results

            _attach_similarity_scores(grouped_results, selected_results, query_embedding)

            # Sort each group by relevance_score (descending) to ensure highest matches
            # appear first. This is needed because the DB sorts by text_boost only,
            # but relevance_score combines both vector similarity and text boost.
            grouped_results["servers"].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            grouped_results["tools"].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            grouped_results["agents"].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            grouped_results["skills"].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            grouped_results["virtual_servers"].sort(
                key=lambda x: x.get("relevance_score", 0), reverse=True
            )
            grouped_results["custom"].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

            logger.info(
                "Hybrid search returned "
                "%d servers, %d tools, %d agents, %d skills, "
                "%d virtual_servers, %d custom (max_results=%d)",
                len(grouped_results["servers"]),
                len(grouped_results["tools"]),
                len(grouped_results["agents"]),
                len(grouped_results["skills"]),
                len(grouped_results["virtual_servers"]),
                len(grouped_results["custom"]),
                max_results,
            )

            return grouped_results

        except Exception as e:
            # Check if this is MongoDB CE without vector search support
            from pymongo.errors import OperationFailure

            if isinstance(e, OperationFailure) and (e.code == 31082 or "vectorSearch" in str(e)):
                # MongoDB CE doesn't support $vectorSearch - fall back to client-side search
                logger.warning(
                    "Vector search not supported (MongoDB CE detected). "
                    "Falling back to client-side cosine similarity search."
                )
                return await self._client_side_search(
                    query,
                    query_embedding,
                    entity_types,
                    max_results,
                    include_draft=include_draft,
                    include_deprecated=include_deprecated,
                    include_disabled=include_disabled,
                )
            elif "vectorSearch" in str(e) or "$search" in str(e):
                # General vector search not supported - fall back to client-side search
                logger.warning(
                    "Vector search not supported by this MongoDB instance. "
                    "Falling back to client-side cosine similarity search."
                )
                return await self._client_side_search(
                    query,
                    query_embedding,
                    entity_types,
                    max_results,
                    include_draft=include_draft,
                    include_deprecated=include_deprecated,
                    include_disabled=include_disabled,
                )

            logger.error(f"Failed to perform hybrid search: {e}", exc_info=True)
            return {
                "servers": [],
                "tools": [],
                "agents": [],
                "skills": [],
                "virtual_servers": [],
                "custom": [],
            }
