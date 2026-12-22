"""The shared ``list_proxied`` query behind nginx config generation.

Five repositories (server, agent, skill, virtual server, custom entity) answer
``list_proxied()`` for the nginx render. Each PROJECTION is genuinely different --
servers fall back to ``proxy_pass_url``/``deployment``, agents to ``url``, skills
and custom records have no native URL, virtual servers are alias-only -- and those
differences stay with the repository that owns them.

What is NOT per-repo is the safety contract around the query, which was replicated
five times:

- the collection is acquired INSIDE the try, so a connection failure fails closed
  like any other error;
- ``_id`` is renamed to ``path`` for the render;
- rows are returned as RAW DICTS, never reconstructed into a model, so one
  bypass-written invalid row cannot crash a reload for every entity;
- any exception returns ``[]``, dropping routes for a single reload tick rather
  than raising into the render.

That contract is load-bearing in a way its size hides. ``nginx_service`` discards
any row whose proxy target does not resolve, so a projection or query mistake does
not raise -- it silently deletes that entity's route on the next reload, and losing
the custom-header fields silently flips ``has_upstream_auth`` to False, forwarding
an upstream request WITHOUT its credential. Five copies meant a sixth entity type
could get it subtly wrong with nothing to catch it.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection

CollectionGetter = Callable[[], Awaitable[AsyncIOMotorCollection]]


async def query_proxied(
    *,
    get_collection: CollectionGetter,
    projection: dict[str, int],
    logger: logging.Logger,
    label: str,
    prepare: Callable[[], Awaitable[None]] | None = None,
) -> list[dict[str, Any]]:
    """Run the indexed ``is_proxied`` query and return raw projected rows.

    Args:
        get_collection: The repository's collection accessor. Passed as a callable
            rather than a collection so that acquisition happens inside the
            fail-closed boundary -- a bad connection must return [], not raise.
        projection: The caller's field projection. Owned by the repository: every
            field here is one the nginx render or ``resolve_proxy_target`` reads.
        logger: The CALLING repository's logger, so a failure is still attributed
            to the entity type it belongs to rather than to this module.
        label: Plural entity name for the error message (e.g. "virtual servers").
        prepare: Optional coroutine to run first, inside the same try. The skill
            repository creates its ``is_proxied`` index lazily and must do that
            here; an index failure has to fail closed with everything else.

    Returns:
        Projected documents with ``_id`` renamed to ``path``, or [] on any error.
    """
    try:
        if prepare is not None:
            await prepare()
        collection = await get_collection()
        cursor = collection.find({"is_proxied": True}, projection)
        rows = []
        async for doc in cursor:
            doc["path"] = doc.pop("_id")
            rows.append(doc)
        return rows
    except Exception as e:
        logger.error(f"Error listing proxied {label} from DocumentDB: {e}", exc_info=True)
        return []
