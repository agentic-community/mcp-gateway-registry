"""Count the records that have no owner account id, and report them.

Records created before owner account ids were recorded carry only an owner
name. ``OWNERSHIP_ID_MATCH_MODE`` decides how they are matched to their
owners. This module counts them per entity type, logs the startup messages
that tell an operator how many there are and what the mode does with them,
and keeps the ``registry_records_without_owner_id`` gauge current.

Every count is one ``count_documents`` query per collection, served by the
``owner_id`` index that each asset repository creates. Counting is advice,
never admission: a failure is logged and never stops the registry.
"""

import asyncio
import logging
import re
from typing import Any

from ..auth.ownership import (
    EXTERNAL_SOURCES,
    OWNER_ID_FIELD,
    SYSTEM_OWNER_NAMES,
    IdMatchMode,
    current_id_match_mode,
)
from ..egress_auth.fallback_key import FALLBACK_KEY_PREFIX
from ..observability.meters import registry_records_without_owner_id
from ..repositories.documentdb.client import (
    get_collection_name,
    get_documentdb_client,
)

logger = logging.getLogger(__name__)

# Entity type (the metric and log label) to the base collection name.
ENTITY_COLLECTIONS: dict[str, str] = {
    "server": "mcp_servers",
    "agent": "mcp_agents",
    "skill": "agent_skills",
    "custom_entity": "mcp_custom_entities",
    "virtual_server": "virtual_servers",
}

# Longest one count query may run on the database, in milliseconds.
COUNT_QUERY_MAX_TIME_MS: int = 5000

# Longest a whole count of every collection may take, in seconds.
COUNT_TIMEOUT_SECONDS: float = 15.0

# Seconds between counts that refresh the gauge.
COUNT_REFRESH_INTERVAL_SECONDS: int = 600

# Release in which the default mode becomes strict.
STRICT_DEFAULT_RELEASE: str = "1.43.0"

# What each mode does with a record that has no owner id.
LEGACY_OWNER_MESSAGES: dict[IdMatchMode, str] = {
    IdMatchMode.LEGACY: "they are matched by owner name",
    IdMatchMode.WARN: "they are matched by owner name and each match is logged",
    IdMatchMode.STRICT: (
        "only admins can change them, and only admins and read-only admins see the "
        "private ones, until an admin sets an owner id"
    ),
}

_refresh_task: asyncio.Task | None = None


def _without_owner_id_filter() -> dict[str, Any]:
    """Build the query for local records whose owner id is missing or unusable.

    Mirrors ``registry.auth.ownership``: an empty or ``name:`` fallback-shaped
    ``owner_id`` counts as none. Peer copies, catalog copies and ASOR agents
    are left out because they never have a local owner, and server version
    documents because they are copies of another version of the same server.

    Returns:
        A MongoDB filter document.
    """
    fallback_pattern = "^" + re.escape(FALLBACK_KEY_PREFIX)
    return {
        "$and": [
            {
                "$or": [
                    {OWNER_ID_FIELD: None},
                    {OWNER_ID_FIELD: ""},
                    {OWNER_ID_FIELD: {"$regex": fallback_pattern}},
                ]
            },
            {"sync_metadata": {"$in": [None, {}]}},
            # Version documents (``{path}:{version}``) are copies of a server's
            # other versions and never carry owner fields; the repository's own
            # count excludes them the same way. No other collection uses ``:``
            # in its ids, so the clause is safe for every asset type.
            {"_id": {"$not": {"$regex": ":"}}},
            {"source": {"$nin": sorted(EXTERNAL_SOURCES)}},
            {"registered_by": {"$nin": sorted(SYSTEM_OWNER_NAMES)}},
        ]
    }


async def _count_or_none() -> dict[str, int] | None:
    """Count records without an owner id, logging any failure.

    Returns:
        The counts per entity type, or None when counting failed or timed out.
    """
    try:
        return await asyncio.wait_for(
            count_records_without_owner_id(),
            timeout=COUNT_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.error(
            "Counting records without owner_id took longer than %.0f seconds; skipped",
            COUNT_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.error("Could not count records without owner_id: %s", exc)
    return None


def _format_counts(
    counts: dict[str, int],
) -> str:
    """Render ``{"server": 3, "skill": 1}`` as ``server=3, skill=1``.

    Entity types with a zero count are left out.
    """
    parts = []
    for entity_type in sorted(counts):
        if counts[entity_type] > 0:
            parts.append(f"{entity_type}={counts[entity_type]}")
    return ", ".join(parts)


def _legacy_owner_warning(
    mode: IdMatchMode,
    counts: dict[str, int],
) -> str:
    """Build the startup WARNING for records without an owner id.

    Args:
        mode: The configured match mode.
        counts: Records without an owner id, per entity type.

    Returns:
        The message text.
    """
    total = sum(counts.values())
    message = (
        f"{total} records have no owner_id ({_format_counts(counts)}); "
        f"{LEGACY_OWNER_MESSAGES[mode]}."
    )
    if mode != IdMatchMode.STRICT:
        message += f" The default becomes strict in {STRICT_DEFAULT_RELEASE}."
    message += " See OWNERSHIP_ID_MATCH_MODE in docs/unified-parameter-reference.md"
    return message


async def _refresh_loop() -> None:
    """Recount at a fixed interval so the gauge stays current."""
    while True:
        await asyncio.sleep(COUNT_REFRESH_INTERVAL_SECONDS)
        await _count_or_none()


async def count_records_without_owner_id() -> dict[str, int]:
    """Count the local records that have no usable owner id, per entity type.

    Runs one ``count_documents`` query per asset collection and stores the
    result in the ``registry_records_without_owner_id`` gauge.

    Returns:
        Entity type to record count, for every type in ``ENTITY_COLLECTIONS``.

    Raises:
        Exception: Whatever the database driver raises; callers that must not
            fail use ``log_records_without_owner_id``.
    """
    db = await get_documentdb_client()
    query = _without_owner_id_filter()
    counts: dict[str, int] = {}
    for entity_type, base_name in ENTITY_COLLECTIONS.items():
        collection = db[get_collection_name(base_name)]
        counts[entity_type] = await collection.count_documents(
            query,
            maxTimeMS=COUNT_QUERY_MAX_TIME_MS,
        )
    registry_records_without_owner_id.set_counts(counts)
    logger.debug("Records without owner_id: %s", counts)
    return counts


async def log_records_without_owner_id() -> None:
    """Log the match mode and how many records still have no owner id.

    One INFO line in every mode. When records without an owner id exist, one
    WARNING with the count per entity type and what the mode does with them.
    Never raises: a failed count is logged as an ERROR and startup continues.
    """
    mode = current_id_match_mode()
    counts = await _count_or_none()
    if counts is None:
        logger.info(
            "OWNERSHIP_ID_MATCH_MODE=%s; records without owner_id: unknown (count failed)",
            mode,
        )
        return
    total = sum(counts.values())
    logger.info("OWNERSHIP_ID_MATCH_MODE=%s; records without owner_id: %d", mode, total)
    if total == 0:
        return
    logger.warning(_legacy_owner_warning(mode, counts))


async def start_owner_count_refresher() -> None:
    """Start the background task that recounts every 10 minutes."""
    global _refresh_task
    if _refresh_task is not None:
        return
    _refresh_task = asyncio.create_task(_refresh_loop())
    logger.info(
        "Started the records-without-owner_id count refresher (every %d seconds)",
        COUNT_REFRESH_INTERVAL_SECONDS,
    )


async def stop_owner_count_refresher() -> None:
    """Stop the background recount task, if it is running."""
    global _refresh_task
    if _refresh_task is None:
        return
    _refresh_task.cancel()
    try:
        await _refresh_task
    except asyncio.CancelledError:
        pass
    _refresh_task = None
