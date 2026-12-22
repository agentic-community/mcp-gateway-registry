# Hybrid Search Architecture

This document describes the hybrid search design for MCP servers and A2A agents in the registry.

## Overview

The registry implements hybrid search that combines semantic (vector) search with lexical (keyword) matching. This approach provides both conceptual understanding of queries and precise matching when users reference entities by name.

## Architecture Diagram

```
                              +-------------------+
                              |   Search Query    |
                              |  "context7 docs"  |
                              +--------+----------+
                                       |
                     +-----------------+-----------------+
                     |                                   |
                     v                                   v
           +------------------+               +-------------------+
           |  Query Embedding |               |  Query Tokenizer  |
           |  (Vector Model)  |               |  (Keyword Extract)|
           +--------+---------+               +---------+---------+
                    |                                   |
                    | [0.12, -0.34, ...]               | ["context7", "docs"]
                    |                                   |
                    v                                   v
           +------------------+               +-------------------+
           |  Vector Search   |               |  Keyword Match    |
           |  (per entity     |               |  (Regex on path,  |
           |   type pipeline) |               |   name, desc,     |
           |  servers: k=30   |               |   tags, metadata, |
           |  agents:  k=30   |               |   tools)          |
           |  skills:  k=30   |               |                   |
           |  virtual: k=30   |               |                   |
           +--------+---------+               +---------+---------+
                    |                                   |
                    | Merged ranked list                | Ranked list #2
                    | (by cosine sim)                   | (by text_boost)
                    |                                   |
                    +----------------+------------------+
                                     |
                                     v
                          +---------------------+
                          | Reciprocal Rank     |
                          | Fusion (RRF, k=60)  |
                          | score = sum of      |
                          | 1/(k + rank) across |
                          | both lists          |
                          +----------+----------+
                                     |
                                     v
                          +---------------------+
                          |  Result Distribution|
                          |  Global ranking     |
                          |  with competitive   |
                          |  soft caps (60%)    |
                          |  up to max_results  |
                          +----------+----------+
                                     |
                                     v
                          +---------------------+
                          |  Score Normalization|
                          |  Min-max to [0, 1]  |
                          |  Drop < 20% floor   |
                          +----------+----------+
                                     |
                                     v
                          +---------------------+
                          |  Result Grouping    |
                          |  + Tool Scoring     |
                          |  (independent per   |
                          |   tool keyword      |
                          |   match strength)   |
                          +---------------------+
```

## Search Flow

### 1. Query Processing

When a search query arrives:

1. **Embedding Generation**: Query is converted to a vector embedding using the configured model (Amazon Bedrock, OpenAI, or local sentence-transformers)

2. **Tokenization**: Query is split into meaningful keywords
   - Non-word characters are removed
   - Stopwords filtered (a, the, is, are, etc.)
   - Tokens shorter than 3 characters removed

### 2. Dual Search Strategy

**Vector Search (Semantic)**
- Uses HNSW index on DocumentDB (production) or application-level cosine similarity on MongoDB CE
- Finds conceptually similar content even with different wording
- Returns results sorted by cosine similarity
- DocumentDB uses a configurable `efSearch` parameter (default 1000) for HNSW recall quality
- Minimum `k=50` ensures small collections are fully covered

**Keyword Search (Lexical)**
- Regex matching on path, name, description, tags, metadata_text, and tool names/descriptions
- Catches explicit references that semantic search might miss
- Runs as separate query due to DocumentDB limitations (no `$unionWith` support)
- Each query keyword is matched independently using case-insensitive regex
- Keyword matches from both vector results and separate keyword query are merged, with the highest boost per document kept

### 3. Score Fusion: Reciprocal Rank Fusion (RRF)

The two retrieval signals (vector similarity and keyword matching) are combined using **Reciprocal Rank Fusion** (RRF), the industry standard used by Elasticsearch, OpenSearch, MongoDB Atlas, and Azure AI Search.

**Why RRF instead of additive scoring:**
- Vector scores (cosine, 0-1) and keyword scores (text_boost, 0-40+) are on incomparable scales
- Naive addition saturates all scores to 1.0 after clamping (this was the previous bug)
- RRF operates on rank positions, not raw scores, sidestepping the normalization problem entirely

**Formula:**

```
RRF_score(doc) = 1/(k + rank_in_vector_list) + 1/(k + rank_in_keyword_list)
```

Where `k = 60` (sensitivity constant). Rank starts at 1 for the top result in each list.

**Properties:**
- A document ranked #1 in both lists gets the maximum score: `2/(60+1) = 0.0328`
- A document in only one list (e.g., no embedding) still gets a score from that list
- No tuning required; k=60 works across all query types

**Configuration:** Set `SEARCH_FUSION_METHOD=legacy` to revert to the previous additive formula. Default is `rrf`.

**Text boost values** (used to build the keyword-ranked list):
| Match Location | Boost Value |
|----------------|-------------|
| Path           | +5.0        |
| Name           | +3.0        |
| Description    | +2.0        |
| Tags           | +1.5        |
| Metadata       | +1.0        |
| Tool (each)    | +1.0        |

### 3a. Score Normalization

After ranking is finalized, RRF scores (which are small numbers like 0.01-0.03) are normalized for display:

1. **Min-max scaling**: Map to [0, 1] where the top result = 1.0
2. **Floor filter**: Results below 20% normalized score are dropped (too weakly related to show)

This ensures the API returns meaningful 0-1 scores that the UI can display as percentages.

### 3b. Tool Scoring

This section covers `matching_tools` inside server results. With tool search documents on (the default), the top-level `tools[]` is ranked from per-tool documents instead; see [Tools](#tools).

Tools within matched servers are scored independently based on how well their name and description match the query tokens. `_score_tool_relevance()` is the single scorer, and it blends a capped raw score with token coverage:

```
raw       = 0.5 per query token found in the tool name
          + 0.3 per query token found only in the description
coverage  = matched_tokens / total_query_tokens
score     = min(1.0, raw) * 0.7 + coverage * 0.3
```

Worked examples for a two-token query:

| Match | Raw | Coverage | Score |
|-------|-----|----------|-------|
| One token in the name | 0.5 | 0.5 | 0.50 |
| One token in the description only | 0.3 | 0.5 | 0.36 |
| Both tokens in the name | 1.0 | 1.0 | 1.00 |

Only tools with a non-zero score are included. A tool that does not match is excluded even if its parent server matched, so `matching_tools` can be shorter than the server's `num_tools`.

**One scorer on every path.** The search repository has four code paths that produce `matching_tools`: the aggregation pipeline in `search()`, the keyword-merge branch of `search()`, `_client_side_search()`, and `_lexical_only_search()`. All four grade in Python with `_score_tool_relevance()`.

This is an invariant worth stating because it was silently violated for four months. The MongoDB `$filter` / `$map` in `_build_text_boost_stage()` used to stamp a literal `"relevance_score": 1.0` on every keyword-matched tool, so the two aggregation-fed paths reported a perfect score for any tool whose name or description matched the query at all. Since DocumentDB supports `$search: {vectorSearch: ...}` and MongoDB CE does not, the flat score appeared on DocumentDB for every query while the local development stack looked correct. The aggregation now selects candidates and emits no score; Python grades what it selected (issue #1752).

The division of labour that follows from this: **Mongo selects candidates, Python scores them.** Do not add a scoring expression to an aggregation stage. There is no way to keep it in step with `_score_tool_relevance()`, and the failure is silent.

### 3c. Absolute vs Rank-Relative Scores

Two different numbers reach the caller, and conflating them causes confusion:

| Field | Meaning | Range | Comparable across queries |
|-------|---------|-------|---------------------------|
| `relevance_score` | Rank-relative, after min-max normalization | 0.0 to 1.0 | No |
| `similarity_score` | Raw cosine similarity to the query | -1.0 to 1.0 | Yes |

`relevance_score` maps the top-ranked result to exactly 1.0 on every query by construction, however weak the match. That is deliberate (see [Score Normalization](#3a-score-normalization)), because raw RRF scores land between 0.01 and 0.03 and rendered as "1% match" for the best possible hit.

The consequence is that a nonsense query still returns a top hit at 1.0. `similarity_score` is the honest absolute number that sits beside it, computed by `_attach_similarity_scores()`. A server can legitimately return `relevance_score: 1.0` with `similarity_score: 0.02`, which means "this was the best of a bad set".

Notes on `similarity_score`:

- It is **not** a 0-to-1 confidence and must not be rendered as a percentage. Negative values are normal and mean the document is less alike than two random vectors would be.
- It is `null` when the query was not embedded (lexical fallback mode).
- It is `null` on tools lifted out of a parent server. Similarity is attached per indexed document path, and a lifted tool carries `server_path` rather than its own `path`. A standalone tool entity, which is its own indexed document, does get a value.

### 4. Score-Before-Filter Pattern

All candidate results are ranked before applying the distribution filter:

1. Vector search returns candidates sorted by cosine similarity (ranked list #1)
2. Keyword search returns matches sorted by text_boost (ranked list #2)
3. RRF merges both lists into a single ranking by ordinal position
4. The `_distribute_results()` function selects up to `max_results` items using global ranking with competitive soft caps (see [Result Distribution](#result-distribution) below)
5. Score normalization maps to [0, 1] and drops results below 20% floor

Documents only in one list (e.g., no embedding, only keyword match) are not penalized. They receive their keyword rank contribution and can still appear in results.

### 5. Diagnostic Logging

Both search paths emit RRF diagnostic log lines:

```
RRF inputs: 378 vector-ranked docs, 12 keyword-ranked docs
RRF score for 'Context7' (type=mcp_server): 0.032787, text_boost=8.0
RRF score for 'AI Registry tools' (type=mcp_server): 0.016529, text_boost=5.0
```

### 5a. Exact Matches for Hyphenated and Dotted Terms

Tokenization (step 1) splits `ABCASD-S1` into `abcasd` and `s1`, then drops `s1` for being short, so on its own a search for an identifier would only look for `abcasd`. When a query contains an identifier-like **joined term**, results that hold the whole term are listed first. A joined term is letters and digits joined by `-` or `.`, containing a letter (`ABCASD-S1`, `v1.2-beta`, `mcp-apps`). It is identifier-like when it contains a digit, or when the query is nothing but joined terms:

- `ABCASD-S1`, `where is ABCASD-S7 deployed.` and `issue-2102`: the digit makes them identifiers, in any query. When a query has terms with digits, only those are used.
- `mcp-apps` or `semantic-search` on their own: used, because the query is just the term.
- `real-time weather data` or `end-to-end testing tools`: not used. Metadata text can hold prose such as "real-time inventory levels", and promoting on a hyphenated word inside a sentence would reorder an ordinary query.

For the terms that are used:

- The term must appear as a whole word in an identifier field: `path`, `name`, a tag, or the metadata text. `ABCASD-S1` does not match `ABCASD-S10` or `XABCASD-S1`, and matching ignores case.
- Descriptions and tools are not considered, because prose contains hyphenated words such as `real-time` that would otherwise reorder ordinary queries.
- The exact matches keep their relative order. Every other result keeps its position relative to the others and its score. An exact match scoring below the best remaining result is raised to that score, so scores stay non-increasing down the list.
- The per-type soft cap in step 6 still applies: when more exact matches of one type than the cap are waiting alongside other types, the extra ones follow through backfill.
- Tokenization, keyword scores, tool grading and the vector side are unchanged. A query whose parts are all too short to keep (`A1-B2`) uses the joined term as its keyword, where before it had no keyword at all.
- On the DocumentDB path, a separate query fetches the documents that hold the term, so the named asset is a candidate even when the keyword query's limit of 10 leaves it out. Those documents join the results after fusion, so the keyword candidates and every other result's rank and score are exactly as without the feature. A query without such a term runs no extra query.

`SEARCH_EXACT_TERM_FIRST_ENABLED=false` turns this off and restores the previous ranking exactly. One INFO line per search reports how many results were listed first, never the query or the term.

### 6. Result Distribution

The `max_results` parameter (range 1-50, default 10) controls how many total results are returned. Results are distributed across entity types using **global ranking with competitive soft caps**.

#### Algorithm

The `_distribute_results()` function in `search_repository.py` implements a two-pass approach:

**Pass 1 -- Pick with soft caps:**
1. Sort all scored candidates by `relevance_score` descending (all entity types on the same 0-1 scale)
2. Walk the sorted list, picking items up to `max_results`
3. If a type reaches its soft cap (`ceil(max_results * 0.6)`), check whether other entity types still have results remaining below in the ranking
4. If other types are waiting: skip this item (enforce cap for diversity)
5. If no other types remain: lift the cap (no point leaving slots empty)

**Pass 2 -- Backfill:**
6. If pass 1 didn't fill all `max_results` slots (because some items were skipped), backfill from the skipped items in score order

#### Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `SOFT_CAP_RATIO` | `0.6` | No single entity type can claim more than 60% of slots when other types are competing |
| Tool extraction limit | `max(3, ceil(max_results * 0.6))` | Scales tool extraction with `max_results`, minimum 3 for backward compatibility |
| Pipeline candidate limit | `max(max_results * 3, 50)` | Fetch enough candidates for global ranking |

#### Examples

**Example 1: Only servers exist (max_results=10)**

A registry with 20 MCP servers and no agents, tools, or skills.

```
Candidates (sorted by relevance_score):
  S(0.95), S(0.93), S(0.91), S(0.89), S(0.87), S(0.85),
  S(0.83), S(0.81), S(0.79), S(0.77), S(0.75), ...

soft_cap = ceil(10 * 0.6) = 6

Pass 1:
  Pick S(0.95) ... S(0.85) -> 6 servers (cap reached)
  S(0.83): cap hit, check remaining types -> only mcp_server left
           -> no competition, cap lifted
  Pick S(0.83) ... S(0.77) -> 4 more servers

Result: 10 servers (no artificial limit when only one type exists)
```

**Example 2: Mixed types (max_results=10)**

A registry with servers, agents, and tools.

```
Candidates (sorted by relevance_score):
  S(0.95), S(0.93), S(0.91), A(0.88), S(0.87), T(0.85),
  S(0.83), A(0.80), S(0.78), T(0.75), A(0.72), S(0.70)

soft_cap = ceil(10 * 0.6) = 6

Pass 1:
  Pick S(0.95), S(0.93), S(0.91)          -> 3 servers
  Pick A(0.88)                              -> 1 agent
  Pick S(0.87), T(0.85), S(0.83), A(0.80) -> 2 more servers, 1 tool, 1 agent
  Pick S(0.78)                              -> 6th server (cap reached)
  T(0.75): pick                             -> 2nd tool
  A(0.72): pick                             -> 10th total (done)

Result: 6 servers, 3 agents, 1 tool = 10 total
  (diverse results, highest relevance wins, cap prevents server dominance)
```

**Example 3: Small max_results (max_results=5)**

```
soft_cap = ceil(5 * 0.6) = 3

With mixed types, the dominant type gets at most 3 slots,
leaving 2 for other types. Similar diversity to the previous
default behavior of 3 per type.
```

**Example 4: Large max_results with one dominant type (max_results=50)**

A registry with 40 servers, 3 agents, and 2 tools.

```
soft_cap = ceil(50 * 0.6) = 30

Pass 1:
  Servers fill 30 slots (cap reached while agents/tools still available)
  3 agents and 2 tools fill 5 slots
  Cap lifted for servers (no more agents/tools)
  12 more servers fill remaining slots

Result: 42 servers, 3 agents, 2 tools = 47 total
  (all available entities returned, servers got the rest)
```

#### Backward Compatibility

With the default `max_results=10`, the soft cap is 6. In a typical registry with multiple entity types, results look similar to the previous 3-per-type behavior: the dominant type gets 5-6 results, others share the rest. The key difference is that `max_results=50` now actually returns up to 50 results instead of being capped at 15 (3 per type * 5 types).

#### Applies to All Search Paths

The same `_distribute_results()` function is used by all three search code paths:

| Search Path | When Used | Integration |
|-------------|-----------|-------------|
| Hybrid (DocumentDB) | Production with vector index | Scored tuples fed directly to `_distribute_results()` |
| Client-side (MongoDB CE) | Local dev without vector search | Dict results converted to tuples, then distributed |
| Lexical-only | When embedding model unavailable | Scores computed from `text_boost / MAX_LEXICAL_BOOST`, then distributed |

### 7. Result Structure

Search returns grouped results (up to `max_results` total, distributed across entity types):

```json
{
  "servers": [
    {
      "path": "/context7",
      "server_name": "Context7 MCP Server",
      "num_tools": 4,
      "relevance_score": 1.0,
      "similarity_score": 0.6412,
      "matching_tools": [
        {"tool_name": "query-docs", "description": "...", "relevance_score": 0.9},
        {"tool_name": "resolve-library-id", "description": "...", "relevance_score": 0.31}
      ]
    }
  ],
  "tools": [
    {
      "server_path": "/context7",
      "tool_name": "query-docs",
      "relevance_score": 0.9,
      "similarity_score": null,
      "inputSchema": {...}
    }
  ],
  "agents": [...],
  "virtual_servers": [
    {
      "path": "/virtual/dev-tools",
      "server_name": "Dev Tools",
      "relevance_score": 0.85,
      "similarity_score": 0.5107,
      "backend_paths": ["/github", "/jira"],
      "backend_count": 2,
      "num_tools": 5,
      "matching_tools": [
        {"tool_name": "create_issue", "description": "...", "relevance_score": 0.45}
      ]
    }
  ],
  "skills": [...]
}
```

## Entity Types

### MCP Servers

**What's included in the embedding:**
- Server name
- Server description
- Tags (prefixed with "Tags: ")
- Metadata text (flattened key-value pairs from server metadata)
- Tool names (each tool's name)
- Tool descriptions (each tool's description)

**What's NOT included in the embedding:**
- Tool inputSchema (JSON schema is stored but not embedded)
- Server path

**Stored document fields:**
- `path`, `name`, `description`, `tags`, `is_enabled`
- `metadata_text` (flattened metadata for keyword search)
- `tools[]` array with `name`, `description`, `inputSchema` per tool
- `embedding` vector
- `metadata` (full server info for reference)

### A2A Agents

**What's included in the embedding:**
- Agent name
- Agent description
- Tags (prefixed with "Tags: ")
- Capabilities (prefixed with "Capabilities: ")
- Metadata text (flattened key-value pairs from agent card metadata)
- Skill names (each skill's name)
- Skill descriptions (each skill's description)

**What's NOT included in the embedding:**
- Agent path
- Skill IDs, tags, and examples

**Stored document fields:**
- `path`, `name`, `description`, `tags`, `is_enabled`
- `metadata_text` (flattened metadata for keyword search)
- `capabilities[]` array
- `embedding` vector
- `metadata` (full agent card for reference)

### Agent Skills

**What's included in the embedding:**
- Skill name
- Skill description
- Tags (prefixed with "Tags: ")
- Metadata text (author, version, custom extra key-value pairs)

**Stored document fields:**
- `path`, `name`, `description`, `tags`, `is_enabled`
- `metadata_text` (author, version, flattened `extra` dict, registry_name for keyword search)
- `embedding` vector
- `metadata` (skill metadata for reference)

### Tools

With `SEARCH_TOOL_DOCUMENTS_ENABLED=true`, the default:

- Each model-visible tool has its own document in a separate collection, `mcp_tool_embeddings_<dimensions>`. Its vector is built from the tool's name, description and parameter names, followed by its server's name, description and tags, so two servers' copies of a generic tool such as `search` get different vectors.
- A search that asks for tools (`entity_types` includes `tool`, or is unset) ranks tool documents by their own vector similarity and keyword overlap (`tool_keyword_score()`: name 3.0, description 2.0, server path or name 1.5, server tag 1.0), fused with the configured method. The best `_tool_extraction_limit(max_results)` tools fill the top-level `tools[]`, the same budget as before.
- On DocumentDB the candidates are the tool collection's vector search hits (`k` over-requested as for servers, then the status filter), and keyword overlap re-ranks those candidates rather than adding its own. A separate keyword query would need a cap, and with no score to sort on it returns the first matches in storage order, an arbitrary set when thousands of tools share a word such as `search`. The client-side path scores every tool document on both signals. Many tools share a keyword score, so ties are broken by similarity rather than by storage order.
- Tool documents are kept in a separate collection because DocumentDB picks its `k` nearest documents before any filter runs. Mixed into the main collection, where tools outnumber servers about ten to one, they would crowd servers, agents and skills out of those `k`. Server, agent and skill results are therefore unchanged.
- `index_server()` writes a server's tool documents every time it runs, copying the server's `is_enabled` and `status` so the status filter applies to its tools, re-embedding only tools whose text or embedding model changed, and deleting tools the server no longer has. `remove_entity()` deletes them with the server, and fails if it cannot, so a deleted server's tools cannot stay searchable.
- Until every server with tools has its tool documents, search uses the behaviour below, because ranking only some servers' tools would hide the rest. Startup does not re-index the catalog, so this is the state after an upgrade or after switching the setting on. `GET /api/admin/embeddings/missing` lists the servers that still need indexing, and `POST /api/admin/embeddings/reindex` builds their documents (up to 100 paths per call). Search checks again at most every 30 seconds and switches over once none are missing.
- Search also uses the behaviour below if the tool collection cannot be read. The lexical-only path always does.

With the setting off:

- Tools are not indexed separately; they are extracted from parent server documents
- When a server matches, its tools are checked for keyword matches
- Top-level `tools[]` array contains full schema (inputSchema)

In both cases, `matching_tools` in server results is a lightweight reference (no schema) carrying `tool_name`, `description`, `relevance_score` and `match_context`, sorted best first, scored as in [Tool Scoring](#3b-tool-scoring).

### Virtual MCP Servers

Virtual MCP Servers are indexed in the unified `mcp_embeddings_{dimensions}` collection (e.g., `mcp_embeddings_384` for 384-dimension models) alongside regular servers and agents, distinguished by `entity_type: "virtual_server"`.

**What's included in the embedding:**
- Server name
- Server description
- Tags (prefixed with "Tags: ")
- Tool names (alias or original name from each tool mapping)
- Tool description overrides (if specified in mappings)

**What's NOT included in the embedding:**
- Virtual server path
- Backend server paths
- Required scopes
- Tool input schemas

**Stored document fields:**
- `path`, `name`, `description`, `tags`, `is_enabled`
- `entity_type`: `"virtual_server"`
- `metadata_text` (created_by for keyword search)
- `tools[]` array with `name` (alias or original) per tool mapping
- `embedding` vector
- `metadata` object containing:
  - `server_name`, `num_tools`, `backend_count`
  - `backend_paths[]` (list of backend server paths)
  - `required_scopes[]`, `supported_transports[]`
  - `created_by`

**Search result structure:**
```json
{
  "virtual_servers": [
    {
      "entity_type": "virtual_server",
      "path": "/virtual/dev-tools",
      "server_name": "Dev Tools",
      "description": "Aggregated development tools",
      "relevance_score": 0.85,
      "similarity_score": 0.5107,
      "tags": ["development", "tools"],
      "backend_paths": ["/github", "/jira"],
      "backend_count": 2,
      "num_tools": 5,
      "matching_tools": [
        {"tool_name": "github_search", "relevance_score": 0.45}
      ]
    }
  ]
}
```

**Two shapes, one set of counts.** Note where `num_tools`, `backend_count` and `backend_paths` live in each representation:

| Representation | Location |
|----------------|----------|
| Stored document | nested under `metadata` |
| Search result entry | flattened onto the entry, with no `metadata` key |

The repository's three `virtual_server` branches copy them out of `metadata` onto the result entry. Response projection must therefore read them from the entry, not from `entry["metadata"]`, which does not exist. Reading only the nested location reported `num_tools: 0` and `backend_count: 0` for every virtual server in search results while `matching_tools` was populated, which is the giveaway that the two shapes were confused.

## Metadata in Search

Custom metadata from servers, agents, skills, and virtual servers is included in semantic embeddings, hybrid/keyword search, and the REST API list endpoint keyword filters. Metadata is flattened to a text string using `flatten_metadata_to_text()` (defined in `registry/utils/metadata.py`):

- Each key name is included as a token
- Scalar values are converted to strings
- List values have each item converted to a string
- Nested dict values have each value converted to a string

For example, a server with metadata `{"source": "agentcore-sync", "region": "us-east-1"}` produces the metadata text: `source agentcore-sync region us-east-1`.

### Hybrid / DocumentDB Search

The flattened metadata text is:
1. Appended to `text_for_embedding` so semantic search captures metadata meaning
2. Stored in `metadata_text` field for keyword/regex matching
3. Matched in the `$or` keyword filter alongside path, name, description, tags, and tools
4. Scored with +1.0 text boost when matched in the `_build_text_boost_stage` pipeline

### REST API List Endpoint Keyword Search (Pure Lexical, No Vectors)

The REST API list endpoints below are **pure lexical search**. They do not use embeddings, vector similarity, or the DocumentDB search index. They load all items from storage, build a searchable text string per item in Python, and perform a case-insensitive substring match. No hybrid or semantic search is involved.

The same `flatten_metadata_to_text()` utility is used to include metadata in these filters:

| Endpoint | Parameter | Search Type | Metadata Handling |
|----------|-----------|-------------|-------------------|
| `GET /api/agents?query=` | `query` | Substring match (lexical only) | Metadata appended to `searchable_text` |
| `GET /api/servers?query=` | `query` | Substring match (lexical only) | Metadata appended to `searchable_text` |
| `GET /api/skills/search?q=` | `q` | Scored substring match (lexical only) | Metadata matched with +0.1 relevance score (author, version, extra) |

For hybrid (vector + keyword) search, use `POST /api/search/semantic` instead.

### Metadata Sources

| Entity Type    | Metadata Source |
|----------------|-----------------|
| MCP Server     | `server_info.get("metadata", {})` |
| A2A Agent      | `agent_card.metadata` |
| Agent Skill    | Author, version, `extra` dict (custom key-value pairs), registry_name |
| Virtual Server | `created_by` field |

## Backend Implementations

### DocumentDB (Production)
- Native HNSW vector index with `$search` aggregation pipeline
- **One global vector search**, then filter and distribute in Python
- `k = min(max_results * VECTOR_SEARCH_OVERREQUEST, efSearch)` candidates, over-requested because the filters run after the search
- Keyword query runs separately and merges results (no `$unionWith` support)
- Text boost calculated in aggregation pipeline using `$regexMatch`

```
Query: "flight booking"
  Vector:  $search vectorSearch (k=200) + $match entity_type $in [types] + $match status
  Keyword: collection.find({$or: [name/path/desc/tags/tools regex match]})

  Candidates merged -> RRF scoring -> _distribute_results -> normalize -> response
```

### Why not one pipeline per entity type

Between June 2026 and issue #1751 this ran a separate pipeline per entity type, intending to stop servers crowding out agents and skills (#1160). It could not work, and the reason is worth recording so nobody rebuilds it.

`$search` selects the nearest `k` documents before `$match` runs. So a pipeline of `$search (k=30)` followed by `$match entity_type=skill` does not return the top 30 skills. It returns whichever of the **global** top 30 happen to be skills. Every per-type pipeline ran the same global search and differed only in what it kept afterwards, so the union across all of them was exactly `k`, never `k` per type. Measured on DocumentDB: four pipelines at `k=30` produced 30 candidates in total.

The loop therefore cost up to five sequential round trips (measured at 59 to 885ms) for the candidate set a single query returns.

It also broke ranking. `_reciprocal_rank_fusion()` treats list position as the vector rank, and the caller passed it the per-type blocks concatenated in loop order. That made entity type outrank similarity, and made the caller's `entity_types` argument order change the results. A single query returns one list in similarity order, which is the input RRF documents.

**Per-type recall needs per-type collections, not per-type queries.** Collection is the only partition DocumentDB offers for vector search: `$search` takes no filter, and vector indexes support no `partial`, `sparse` or `compound` options. Splitting the embeddings collection by entity type would make `k` genuinely per-type. That is not implemented; the trade-off is a reindex and more indexes to maintain.

### MongoDB CE (Development/Local)
- No native vector search support (`$vectorSearch` not available)
- Falls back to application-level search (in Python backend, not the calling agent):
  1. Fetch all documents from collection
  2. Build vector-ranked list: compute cosine similarity for docs with embeddings
  3. Build keyword-ranked list: compute text_boost for all docs (including those without embeddings)
  4. Apply RRF to merge both ranked lists
  5. Normalize scores and filter below floor
- Same API contract as DocumentDB implementation
- Documents without embeddings are still discoverable via keyword ranking

## Lexical Fallback Mode

When the embedding model is unavailable (misconfigured, network issues, API key expired, model not found), the search system automatically degrades to **lexical-only mode** instead of failing entirely.

### How It Works

1. **Detection**: On the first search request, if the embedding model fails to generate a query vector, the `_embedding_unavailable` flag is set in `DocumentDBSearchRepository`
2. **Fallback**: All subsequent searches skip embedding generation and use `_lexical_only_search()` instead
3. **Error Caching**: The `SentenceTransformersClient` caches load errors in `_load_error` to avoid repeated download attempts (e.g., hitting HuggingFace on every call)
4. **Indexing**: When the model is unavailable during startup, servers and agents are indexed without embeddings. Documents are stored with empty embedding vectors
5. **Response**: The API response includes a `search_mode` field set to `"lexical-only"` (instead of the normal `"hybrid"`) so callers know the search quality is reduced

### Lexical-Only Search Flow

```
                          +-------------------+
                          |   Search Query    |
                          |  "context7 docs"  |
                          +--------+----------+
                                   |
                                   v
                       +-----------------------+
                       | Embedding Model Check |
                       | _embedding_unavailable|
                       | == True?              |
                       +-----------+-----------+
                                   |
                          Yes (fallback)
                                   |
                                   v
                       +-----------------------+
                       |  Keyword Tokenization |
                       |  ["context7", "docs"] |
                       +-----------+-----------+
                                   |
                                   v
                       +-----------------------+
                       |  MongoDB Aggregation  |
                       |  $regexMatch on path, |
                       |  name, description,   |
                       |  tags, metadata,      |
                       |  tools                |
                       +-----------+-----------+
                                   |
                                   v
                       +-----------------------+
                       |  Text Boost Scoring   |
                       |  Normalized by         |
                       |  MAX_LEXICAL_BOOST     |
                       |  (12.5)               |
                       +-----------+-----------+
                                   |
                                   v
                       +-----------------------+
                       |  Result Grouping      |
                       |  search_mode:         |
                       |  "lexical-only"       |
                       +-----------------------+
```

### Scoring in Lexical-Only Mode

In lexical-only mode, the text boost score is normalized to a 0-1 range using a fixed denominator (`MAX_LEXICAL_BOOST = 13.5`):

```
relevance_score = text_boost / MAX_LEXICAL_BOOST
```

The same boost weights from hybrid mode apply:

| Match Location | Boost Value |
|----------------|-------------|
| Path           | +5.0        |
| Name           | +3.0        |
| Description    | +2.0        |
| Tags           | +1.5        |
| Metadata       | +1.0        |
| Tool (each)    | +1.0        |

Note that these boosts score the **document**, not its tools. Tool-level scores come from `_score_tool_relevance()` in Python on this path as well, so a lexical-only search grades tools exactly as hybrid search does. `similarity_score` is `null` in this mode, since no embedding was produced.

### Recovery

When the embedding model becomes available again (e.g., after a restart with correct configuration), the system automatically returns to full hybrid search mode. The `_embedding_unavailable` flag and `_load_error` cache are per-process and reset on restart.

## HNSW Tuning (DocumentDB)

| Parameter | Default | Env var | Description |
|-----------|---------|---------|-------------|
| `k` | `min(max_results * 20, efSearch / 2)` | derived | Nearest neighbours the search returns. Over-requested on purpose, see below. |
| `efSearch` | `1000` | `VECTOR_SEARCH_EF_SEARCH` | HNSW traversal queue size, the equivalent of `numCandidates` in MongoDB Atlas. Higher improves recall and costs latency. Range 1-1000, the DocumentDB ceiling, so a typo fails at startup rather than on every query. |
| overrequest multiplier | `20` | `VECTOR_SEARCH_OVERREQUEST` | Multiplier on `max_results` that produces `k`. Range 1-1000. |

`k` and `efSearch` answer different questions and are set independently. `efSearch` is a quality dial, an absolute ceiling on how hard the traversal works. `k` comes from the caller's `max_results`, scaled.

They are coupled by one physical constraint: HNSW cannot return more candidates than its queue holds. `k` is clamped to **half** the queue rather than all of it, because a queue exactly the size of the result set leaves the traversal no room to explore past what it has already committed to returning, which costs recall at the tail of `k`. At the default multiplier the clamp only binds above `max_results=25`.

### Why k over-requests

`$search` selects the nearest `k` documents **before** any `$match` runs, and DocumentDB offers no filter option inside the operator. So the entity-type and status filters run afterwards, and whatever they discard is lost with nothing to refill it. `k` therefore has to cover the expected loss.

MongoDB Atlas calls this the overrequest pattern and recommends `numCandidates` at least 20 times the returned count. The same logic applies here with `efSearch` in that role.

`k` can never usefully exceed `efSearch`, because the traversal queue bounds how many candidates the search can return. Hence the `min()`.

### The limit worth knowing

Recall from post-filtering tracks two things: how much of the corpus `k` retrieves, and how dense the wanted documents are within it. Measured on a 396-document corpus where only 23% of documents were enabled, a narrow `entity_types=["skill"]` query recovered 8 of 8 expected results once `k` exceeded the corpus, and 0 to 5 at `k=30`.

Since `efSearch` caps at 1000, `k` caps at 1000, so coverage falls as a registry grows:

| Corpus | `k=1000` covers | Narrow-query parity with the client-side path |
|--------|-----------------|-----------------------------------------------|
| ~400 | exhaustive | exact |
| ~1300 | 76% | exact |
| 3000 | 34% | degraded |
| 10,000+ | under 10% | poor |

The search logs its coverage (`k`, corpus size, percentage, survivor count) on every query, and warns when the survivor count falls below `max_results` while coverage is under 50%. Two levers when that fires: raise `VECTOR_SEARCH_OVERREQUEST`, or reduce the share of disabled and draft assets, which is usually the larger factor.

MongoDB CE and Atlas take the client-side path, which filters inside the `find()` before ranking. These settings are inert there.

## Lifecycle Status Filtering

Search results respect the lifecycle status of assets (servers, agents, skills). By default, **deprecated** and **draft** assets are excluded from search results. Only **active** and **beta** assets appear.

### How It Works

1. **Index-Time**: When an asset is indexed for search, its `status` field is stored in the search document alongside other fields (`path`, `name`, `description`, `tags`, `is_enabled`, etc.)

2. **Query-Time**: The `_build_status_filter()` function constructs a MongoDB `$match` filter that excludes assets by lifecycle status:

```python
# Default behavior: exclude deprecated and draft
{
    "$or": [
        {"status": {"$nin": ["deprecated", "draft"]}},
        {"status": {"$exists": False}}  # Treat missing field as active
    ]
}
```

3. **Opt-In Inclusion**: Callers can include filtered assets using request parameters:
   - `include_deprecated: true` -- Include deprecated assets in results
   - `include_draft: true` -- Include draft assets in results
   - `include_disabled: true` -- Include disabled assets (is_enabled=False) in results

### Search Request Example

```json
{
    "query": "feature flags",
    "entity_types": ["skill"],
    "max_results": 10,
    "include_deprecated": true,
    "include_draft": false
}
```

### Status Values

| Status | Default in Search | Description |
|--------|-------------------|-------------|
| `active` | Included | Asset is active and ready for use |
| `beta` | Included | Asset is in beta testing phase |
| `deprecated` | **Excluded** | Asset is deprecated and may be removed |
| `draft` | **Excluded** | Asset is in draft mode, not ready for production |

### Indexed Document Fields

The `status` field is stored in the search document for all entity types:

| Entity Type | Status Source |
|-------------|--------------|
| MCP Server | `server_info.get("status", "active")` |
| A2A Agent | `agent_card.status` (default: `"active"`) |
| Agent Skill | `skill.status` (default: `"active"`) |
| Virtual Server | Not applicable (always active) |

Documents indexed before this feature (without a `status` field) are treated as `active` by the `$exists: False` fallback in the filter.

### Filter Application

The status filter is applied consistently across all three search code paths:

| Search Path | Filter Location |
|-------------|-----------------|
| Hybrid (DocumentDB) | Pre-filter in `$search` pipeline via `_build_status_filter()` |
| Client-side (MongoDB CE) | Query filter in `collection.find()` |
| Lexical-only | Aggregation `$match` stage |

### Re-indexing

When an asset's lifecycle status changes (e.g., from `active` to `deprecated`), the asset is re-indexed via the normal update flow. The search document's `status` field is updated, and subsequent searches will respect the new status.

## Performance Considerations

1. **Result Distribution**: Global ranking with competitive soft caps limits results to `max_results` (default 10, max 50). The distribution algorithm is O(n) where n is the candidate set size (at most 150 documents).
2. **RRF is O(n)**: Merging two ranked lists by ID lookup is linear, negligible overhead.
3. **Index Reuse**: HNSW index parameters (m=16, efConstruction=128) optimized for recall
4. **efSearch Tuning**: Defaults to 1000, the DocumentDB maximum, which is near-exact for registries of a few thousand documents
5. **Embedding Caching**: Lazy-loaded model with singleton pattern
6. **Keyword Fallback**: Separate query ensures explicit matches are not missed
7. **Error Caching**: Failed model loads are cached to avoid repeated download/API attempts
8. **Score Normalization**: O(n) min-max pass after ranking is finalized; no impact on search latency

## Example: Why RRF Matters

Query: "context7"

- **Vector-only**: Might return documentation servers with similar semantic content
- **Keyword-only**: Finds exact match but misses semantically related servers
- **RRF**: Ranks /context7 at top (keyword rank #1 contributes 1/61) while including semantically similar alternatives (which rank high in the vector list)

Query: "strava" (server name match, tools don't contain the word)

- **Old behavior**: Server shows at 100%, all 13 tools show at 80% (hardcoded)
- **RRF behavior**: Server shows at high score (keyword rank #1), only tools with "strava" in name/description appear in tool results. Generic tools like `getStats` are excluded.

Query: "coding assistants" (semantic concept)

- **Old behavior**: Everything saturates to 100% match (cosine + any text_boost > 1.0 after clamp)
- **RRF behavior**: Top results show 80-100%, lower results show 30-50%, below-20% results excluded. Users can see meaningful ranking differences.
