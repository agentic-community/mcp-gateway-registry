"""Compare-and-set writes of a record's owner fields.

The admin ownership API sets ``owner_id``, ``owner_provider`` and, when it
changes an owner, the owner name. Each write names the state the admin saw
(``expected``), so a record that changed in between is left alone. Only the
owner fields are written: nothing is re-embedded, re-indexed or re-validated,
and no credential is touched, because who owns a record does not change where
it points.
"""

import logging
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection

logger = logging.getLogger(__name__)


async def set_owner_fields_if_unchanged(
    collection: AsyncIOMotorCollection,
    collection_name: str,
    record_id: str,
    expected: dict[str, Any],
    fields: dict[str, Any],
) -> bool:
    """Set ``fields`` on one document while it still matches ``expected``.

    Args:
        collection: The asset collection.
        collection_name: Collection name, for the log line.
        record_id: The document's ``_id``.
        expected: Filter clauses the document must still match.
        fields: Fields to set.

    Returns:
        True when the document matched and was written; False when it is
        missing or no longer matches.
    """
    query = {"_id": record_id, **expected}
    result = await collection.update_one(query, {"$set": fields})
    if result.matched_count == 0:
        logger.info(
            "Owner fields not set on %s in %s: the record changed or is gone",
            record_id,
            collection_name,
        )
        return False
    logger.info("Set owner fields %s on %s in %s", sorted(fields), record_id, collection_name)
    return True
