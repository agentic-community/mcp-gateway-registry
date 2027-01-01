"""Search documents for single MCP tools.

Each tool is embedded with its server's name, description and tags, so copies of
a generic tool such as ``search`` on different servers get different vectors.
"""

import hashlib
from typing import Any

from ...core.config import embedding_config
from ...core.mcp_apps import stored_ui_resource_uri
from ...utils.embedding_text import EmbeddingText
from ...utils.tool_annotations import stored_tool_annotations


def _tool_text(
    tool: dict[str, Any],
    input_schema: dict[str, Any],
    server_info: dict[str, Any],
) -> str:
    """Return the text a tool is embedded from, tool first in case a model truncates it."""
    properties = input_schema.get("properties") if isinstance(input_schema, dict) else None
    parameters = ", ".join(properties) if isinstance(properties, dict) else ""
    server_name = server_info.get("server_name")
    tags = ", ".join(server_info.get("tags") or [])
    return EmbeddingText(
        head=[
            tool["name"],
            tool.get("description") or "",
            f"Parameters: {parameters}" if parameters else "",
        ],
        tail=[
            f"Server: {server_name}" if server_name else "",
            server_info.get("description") or "",
            f"Tags: {tags}" if tags else "",
        ],
    ).full()


def build_tool_documents(
    server_path: str,
    server_info: dict[str, Any],
    tools: list[dict[str, Any]],
    is_enabled: bool,
) -> list[dict[str, Any]]:
    """Build one search document per named tool, without its embedding.

    The server's enabled flag and status are copied, so the filter that hides a
    disabled or draft server hides its tools too.
    """
    model = embedding_config.get_embedding_metadata()
    documents: list[dict[str, Any]] = []
    for tool in tools:
        if not tool.get("name"):
            continue
        input_schema = tool.get("inputSchema") or tool.get("schema") or {}
        text = _tool_text(tool, input_schema, server_info)
        # Two models can share a vector size, so the hash covers the model too.
        hashed = f"{model['provider']}:{model['model']}:{text}"
        documents.append(
            {
                "_id": f"{server_path}::{tool['name']}",
                "server_path": server_path,
                "server_name": server_info.get("server_name") or "",
                "server_tags": server_info.get("tags") or [],
                "tool_name": tool["name"],
                "description": tool.get("description") or "",
                "inputSchema": input_schema,
                "ui_resource_uri": stored_ui_resource_uri(tool),
                "annotations": stored_tool_annotations(tool),
                "is_enabled": is_enabled,
                "status": server_info.get("status", "active"),
                "text_for_embedding": text,
                "content_hash": hashlib.sha256(hashed.encode()).hexdigest()[:16],
            }
        )
    return documents


def format_tool_result(
    document: dict[str, Any],
    relevance_score: float,
    similarity_score: float | None,
) -> dict[str, Any]:
    """Shape a tool document like a tool taken from a server hit."""
    result = {
        "entity_type": "tool",
        "server_path": document["server_path"],
        "server_name": document["server_name"],
        "tool_name": document["tool_name"],
        "description": document["description"],
        "inputSchema": document["inputSchema"],
        "ui_resource_uri": document["ui_resource_uri"],
        "annotations": document["annotations"],
        "relevance_score": relevance_score,
        "match_context": document["description"] or f"Tool: {document['tool_name']}",
    }
    if similarity_score is not None:
        result["similarity_score"] = similarity_score
    return result
