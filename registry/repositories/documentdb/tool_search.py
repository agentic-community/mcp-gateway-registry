"""Per-tool search documents: building, keyword scoring and result shaping.

A server's search entry has one vector built from all of its tools, so a tool
can only be found through its server, and tools inside a server hit are ranked
by keyword overlap alone. A request phrased the way a user would say it shares
few words with a tool's name, and a generic tool such as ``search`` can never
outrank its copies on other servers.

Here every model-visible tool gets its own document, embedded from the tool's
name, description and parameter names followed by its server's name,
description and tags, so two copies of ``search`` on different servers get
different vectors. The documents live in their own collection: on DocumentDB a
vector search picks its k nearest documents before any filter runs, and ten
times as many tool documents in the shared collection would crowd servers,
agents and skills out of those k.

The functions here are pure, so the repository keeps only the database calls.
"""

import hashlib
from typing import Any

from ...core.mcp_apps import stored_ui_resource_uri
from ...utils.embedding_text import EmbeddingText
from ...utils.tool_annotations import stored_tool_annotations
from .client import get_collection_name

# The entity type callers ask for, as in entity_types=["mcp_server", "tool"].
TOOL_ENTITY_TYPE: str = "tool"
# Separates the server path from the tool name in a document id. Server paths
# never contain it, so ids cannot collide across servers.
TOOL_ID_SEPARATOR: str = "::"
# Keyword weights for a tool document: its own name counts most, then its
# description, then the server it belongs to.
TOOL_NAME_WEIGHT: float = 3.0
TOOL_DESCRIPTION_WEIGHT: float = 2.0
TOOL_SERVER_WEIGHT: float = 1.5
TOOL_TAG_WEIGHT: float = 1.0


def _parameter_names(
    input_schema: dict[str, Any] | None,
) -> list[str]:
    """Return the top-level parameter names of a tool's JSON input schema."""
    if not isinstance(input_schema, dict):
        return []
    properties = input_schema.get("properties")
    if not isinstance(properties, dict):
        return []
    return [str(name) for name in properties]


def _input_schema(
    tool: dict[str, Any],
) -> dict[str, Any]:
    """Return a tool's input schema, accepting the MCP and the legacy key."""
    return tool.get("inputSchema") or tool.get("schema") or {}


def _matches(
    tokens: list[str],
    text: str,
) -> bool:
    """Return True if any lowercased query token occurs in the text."""
    if not tokens or not text:
        return False
    lowered = text.lower()
    return any(token in lowered for token in tokens)


def tool_collection_name(
    dimensions: int,
) -> str:
    """Name the tool-document collection for an embedding size."""
    return get_collection_name(f"mcp_tool_embeddings_{dimensions}")


def tool_document_id(
    server_path: str,
    tool_name: str,
) -> str:
    """Return the id of a tool's search document."""
    return f"{server_path}{TOOL_ID_SEPARATOR}{tool_name}"


def tool_embedding_text(
    tool: dict[str, Any],
    server_name: str,
    server_description: str,
    server_tags: list[str],
) -> EmbeddingText:
    """Build the text a tool document is embedded from.

    The tool comes first, so a model that truncates long input keeps it. The
    server context comes after, which is what separates two copies of the same
    generic tool.
    """
    head = [tool.get("name") or "", tool.get("description") or ""]
    parameters = _parameter_names(_input_schema(tool))
    if parameters:
        head.append("Parameters: " + ", ".join(parameters))
    tail = [f"Server: {server_name}" if server_name else "", server_description or ""]
    if server_tags:
        tail.append("Tags: " + ", ".join(server_tags))
    return EmbeddingText(head=head, tail=tail)


def build_tool_documents(
    server_path: str,
    server_info: dict[str, Any],
    tools: list[dict[str, Any]],
    is_enabled: bool,
) -> list[dict[str, Any]]:
    """Build one search document per tool, without embeddings.

    Each document copies the server's enabled flag and lifecycle status, so the
    status filter that hides disabled or draft servers hides their tools too.
    ``content_hash`` covers only the embedded text: when it matches the stored
    document, the stored vector is reused.

    Args:
        server_path: The server's registry path, such as "/github".
        server_info: The server record being indexed.
        tools: The server's model-visible tools.
        is_enabled: Whether the server is enabled.

    Returns:
        Documents ready to store once ``embedding`` is set.
    """
    server_name = server_info.get("server_name") or ""
    server_description = server_info.get("description") or ""
    server_tags = list(server_info.get("tags") or [])
    documents: list[dict[str, Any]] = []
    for tool in tools:
        tool_name = tool.get("name") or ""
        if not tool_name:
            continue
        embedding_text = tool_embedding_text(tool, server_name, server_description, server_tags)
        text = embedding_text.full()
        documents.append(
            {
                "_id": tool_document_id(server_path, tool_name),
                "server_path": server_path,
                "server_name": server_name,
                "server_description": server_description,
                "server_tags": server_tags,
                "tool_name": tool_name,
                "description": tool.get("description") or "",
                "inputSchema": _input_schema(tool),
                "ui_resource_uri": stored_ui_resource_uri(tool),
                "annotations": stored_tool_annotations(tool),
                "is_enabled": is_enabled,
                "status": server_info.get("status", "active"),
                "text_for_embedding": text,
                "content_hash": hashlib.sha256(text.encode()).hexdigest()[:16],
                "indexed_at": server_info.get("updated_at", server_info.get("registered_at")),
            }
        )
    return documents


def tool_keyword_score(
    document: dict[str, Any],
    query_tokens: list[str],
) -> float:
    """Score a tool document on keyword overlap with the query.

    Zero means no query word occurs in the tool, its server or its tags.
    """
    score = 0.0
    if _matches(query_tokens, document.get("tool_name") or ""):
        score += TOOL_NAME_WEIGHT
    if _matches(query_tokens, document.get("description") or ""):
        score += TOOL_DESCRIPTION_WEIGHT
    server_text = f"{document.get('server_path') or ''} {document.get('server_name') or ''}"
    if _matches(query_tokens, server_text):
        score += TOOL_SERVER_WEIGHT
    if any(_matches(query_tokens, tag) for tag in document.get("server_tags") or []):
        score += TOOL_TAG_WEIGHT
    return score


def format_tool_result(
    document: dict[str, Any],
    relevance_score: float,
    similarity_score: float | None,
) -> dict[str, Any]:
    """Shape a tool document as a search result, in the same form as a tool
    lifted out of a server hit, so the search route treats both alike."""
    result = {
        "entity_type": TOOL_ENTITY_TYPE,
        "server_path": document.get("server_path", ""),
        "server_name": document.get("server_name", ""),
        "tool_name": document.get("tool_name", ""),
        "description": document.get("description", ""),
        "inputSchema": document.get("inputSchema") or {},
        "ui_resource_uri": document.get("ui_resource_uri"),
        "annotations": document.get("annotations"),
        "relevance_score": relevance_score,
        "match_context": document.get("description") or f"Tool: {document.get('tool_name', '')}",
    }
    if similarity_score is not None:
        result["similarity_score"] = similarity_score
    return result
