"""Shared fail-closed reads for server tool override state."""

from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection

from common.storage.client import get_collection_name, get_documentdb_client


def server_path_variants(
    path: str,
) -> list[str]:
    """Return both trailing-slash forms of a server path, caller form first."""
    stem = "/" + path.strip("/")
    variants = [stem, stem + "/"]
    if path in variants:
        variants.remove(path)
        variants.insert(0, path)
    return variants


async def get_tool_overrides(
    collection: AsyncIOMotorCollection,
    path: str,
) -> dict[str, Any]:
    """Read a server's tool overrides from an existing collection handle."""
    document = await collection.find_one(
        {"_id": {"$in": server_path_variants(path)}},
        {"tool_overrides": 1},
    )
    if not document:
        return {}
    overrides = document.get("tool_overrides") or {}
    return overrides if isinstance(overrides, dict) else {}


async def get_blocked_tools(
    collection: AsyncIOMotorCollection,
    path: str,
) -> set[str]:
    """Return blocked tool names, raising backend failures so callers deny."""
    overrides = await get_tool_overrides(collection, path)
    return {
        name
        for name, entry in overrides.items()
        if isinstance(entry, dict) and entry.get("blocked") is True
    }


async def load_blocked_tools(
    path: str,
) -> set[str]:
    """Read blocked tools through the shared DocumentDB client."""
    database = await get_documentdb_client()
    collection = database[get_collection_name("mcp_servers")]
    return await get_blocked_tools(collection, path)
