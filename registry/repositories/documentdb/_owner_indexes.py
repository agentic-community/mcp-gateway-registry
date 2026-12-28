"""Indexes on the owner fields of an asset collection.

Every asset collection stores its owner's name (``registered_by``, ``owner``
or ``created_by``) and, for records created since owner ids were recorded, the
owner's account id (``owner_id``). Two indexes back the queries on them: one
on ``owner_id`` alone and one on ``(<name field>, owner_id)``.

Neither index is sparse. A query for records that still have no account id
matches ``owner_id: None``, which a sparse index cannot answer.
"""

import logging

from motor.motor_asyncio import AsyncIOMotorCollection

logger = logging.getLogger(__name__)

OWNER_ID_INDEX_FIELD: str = "owner_id"


async def ensure_owner_indexes(
    collection: AsyncIOMotorCollection,
    collection_name: str,
    name_field: str,
) -> None:
    """Create the owner indexes on a collection if they are missing.

    Index creation is an optimization, never a correctness requirement, so a
    failure is logged and this never raises.

    Args:
        collection: The asset collection.
        collection_name: Collection name, for the log line.
        name_field: The collection's owner name field.
    """
    index_specs = [
        ([(OWNER_ID_INDEX_FIELD, 1)], "idx_owner_id"),
        ([(name_field, 1), (OWNER_ID_INDEX_FIELD, 1)], f"idx_{name_field}_owner_id"),
    ]
    for keys, index_name in index_specs:
        try:
            await collection.create_index(keys, name=index_name)
        except Exception as exc:
            logger.warning(
                "Could not create index %s on %s: %s",
                index_name,
                collection_name,
                exc,
            )
