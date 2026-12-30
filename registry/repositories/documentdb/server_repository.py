"""DocumentDB-based repository for MCP server storage."""

import asyncio
import logging
import re
from datetime import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection
from pymongo.errors import DuplicateKeyError

from ...exceptions import AssetIdConflictError
from ...utils.metadata import build_metadata_set_stage, project_metadata
from ...utils.url_normalize import ENTITY_TYPE_SERVER, NORMALIZED_IDENTITY_URL_FIELD
from ..interfaces import ServerRepositoryBase
from ._identity_url_sidecar import (
    backfill_normalized_identity_url,
    ensure_is_proxied_index,
    ensure_normalized_identity_url_index,
    find_by_normalized_identity_url,
    populate_normalized_identity_url,
)
from ._owner_indexes import ensure_owner_indexes
from ._owner_writes import set_owner_fields_if_unchanged
from ._unique_id_index import (
    backfill_missing_id,
    ensure_unique_id_index,
    find_doc_by_id,
)
from .client import get_collection_name, get_documentdb_client

logger = logging.getLogger(__name__)


class DocumentDBServerRepository(ServerRepositoryBase):
    """DocumentDB implementation of server repository."""

    def __init__(self):
        self._collection: AsyncIOMotorCollection | None = None
        self._collection_name = get_collection_name("mcp_servers")
        # Guards the one-shot index/backfill block so two coroutines
        # racing on the first _get_collection call don't both run the
        # backfill cursor. The lock is constructed lazily inside the
        # method so it binds to the running event loop, not the loop
        # active at __init__ time (factories may run before the loop
        # exists).
        self._init_lock: asyncio.Lock | None = None

    async def _get_collection(self) -> AsyncIOMotorCollection:
        """Get DocumentDB collection.

        On first acquisition we also create the sparse index on the
        ``_identity_url_normalized`` sidecar field (used by
        :meth:`find_by_identity_url` for registration dedup as an
        indexed ``$eq`` lookup) and lazily backfill the sidecar onto
        documents registered before this field existed. The init
        block runs under an asyncio.Lock so concurrent callers don't
        race on the backfill cursor; the second caller observes the
        already-populated ``self._collection`` and returns
        immediately.
        """
        if self._collection is not None:
            return self._collection
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._collection is not None:
                return self._collection
            db = await get_documentdb_client()
            collection = db[self._collection_name]
            await ensure_normalized_identity_url_index(
                collection,
                self._collection_name,
            )
            # Index backing list_proxied() (partial, with plain fallback for
            # DocumentDB; never raises). See ensure_is_proxied_index.
            await ensure_is_proxied_index(collection, self._collection_name)
            await backfill_normalized_identity_url(
                collection,
                self._collection_name,
                ENTITY_TYPE_SERVER,
            )
            # Unique id index (#1276): backfill legacy rows BEFORE building
            # the unique partial index, so the build never fails on missing ids.
            await backfill_missing_id(collection, self._collection_name)
            await ensure_unique_id_index(collection, self._collection_name)
            # Owner id indexes (never raise). See ensure_owner_indexes.
            await ensure_owner_indexes(collection, self._collection_name, "registered_by")
            # Publish only after the index + backfill are in place so
            # other coroutines never see a half-initialized state.
            self._collection = collection
            return self._collection

    async def load_all(self) -> None:
        """Load all servers from DocumentDB."""
        logger.info(f"Loading servers from DocumentDB collection: {self._collection_name}")
        collection = await self._get_collection()

        try:
            count = await collection.count_documents({})
            logger.info(f"Loaded {count} servers from DocumentDB")
        except Exception as e:
            logger.error(f"Error loading servers from DocumentDB: {e}", exc_info=True)

    async def get(
        self,
        path: str,
    ) -> dict[str, Any] | None:
        """Get server by path.

        Matches either trailing-slash form of the stored ``_id``, the caller's
        spelling first.
        """
        logger.debug(
            f"DocumentDB READ: Getting server with path='{path}' from collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        try:
            server_info = None
            for index, candidate in enumerate(self._path_variants(path)):
                if index:
                    logger.debug(f"DocumentDB READ: Trying alternate path '{candidate}'")
                server_info = await collection.find_one({"_id": candidate})
                if server_info:
                    break

            if server_info:
                server_info["path"] = server_info.pop("_id")
                logger.debug(
                    f"DocumentDB READ: Found server '{server_info.get('server_name', 'unknown')}' at '{path}'"
                )
            else:
                logger.debug(f"DocumentDB READ: Server not found at '{path}'")
            return server_info
        except Exception as e:
            logger.error(f"Error getting server '{path}' from DocumentDB: {e}", exc_info=True)
            return None

    async def list_all(
        self,
        exclude_tool_list: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """List all servers.

        Args:
            exclude_tool_list: If True, project out the ``tool_list`` field so
                heavy tool schemas are not transferred from the database.
        """
        logger.debug(
            f"DocumentDB READ: Listing all servers from collection '{self._collection_name}' "
            f"(exclude_tool_list={exclude_tool_list})"
        )
        collection = await self._get_collection()

        projection = {"tool_list": 0} if exclude_tool_list else None

        try:
            cursor = collection.find({}, projection)
            servers = {}
            async for doc in cursor:
                path = doc.pop("_id")
                doc["path"] = path
                servers[path] = doc
            logger.info(
                f"DocumentDB READ: Retrieved {len(servers)} servers from collection '{self._collection_name}'"
            )
            return servers
        except Exception as e:
            logger.error(f"Error listing servers from DocumentDB: {e}", exc_info=True)
            return {}

    async def list_proxied(self) -> list[dict[str, Any]]:
        """Projected list of proxied servers for the nginx render hot path.

        Indexed ``is_proxied=True`` query projecting only the fields the render +
        resolve_proxy_target need: is_enabled (disabled -> no route), the
        federation guard (sync_metadata), and the native fallback (proxy_pass_url
        + deployment). Fail-closed: any error (incl. collection acquisition)
        returns [] so a transient DB blip drops routes for one reload tick rather
        than raising into the render.
        """
        projection = {
            "is_proxied": 1,
            "is_enabled": 1,
            "proxy_target_url": 1,
            "proxy_streaming": 1,
            "custom_header_names": 1,
            "custom_header_overridable_names": 1,
            "proxy_resolved_ips": 1,
            "proxy_target_host": 1,
            "proxy_disabled_reason": 1,
            "proxy_pass_url": 1,
            "deployment": 1,
            "sync_metadata": 1,
        }
        try:
            collection = await self._get_collection()
            cursor = collection.find({"is_proxied": True}, projection)
            rows = []
            async for doc in cursor:
                doc["path"] = doc.pop("_id")
                rows.append(doc)
            return rows
        except Exception as e:
            logger.error(f"Error listing proxied servers from DocumentDB: {e}", exc_info=True)
            return []

    async def list_paginated(
        self,
        skip: int = 0,
        limit: int = 100,
        exclude_tool_list: bool = False,
        metadata_paths: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """List servers with DB-level skip/limit pagination.

        Args:
            skip: Number of documents to skip.
            limit: Maximum number of documents to return.
            exclude_tool_list: If True, project out the ``tool_list`` field so
                heavy tool schemas are not transferred from the database.
            metadata_paths: If provided, rebuild metadata to contain only these
                dot-paths via an aggregation pipeline. Falls back to full metadata
                + Python prune on any pipeline error (Issue #1277).

        Returns:
            Dictionary mapping server path to server info for the requested page.
        """
        logger.debug(
            f"DocumentDB READ: Listing paginated servers (skip={skip}, limit={limit}) "
            f"from collection '{self._collection_name}' (exclude_tool_list={exclude_tool_list})"
        )
        collection = await self._get_collection()

        # When metadata_paths is provided, use an aggregation pipeline to project
        # the metadata subdocument at the DB level (avoids transferring large blobs).
        if metadata_paths:
            try:
                set_stage = build_metadata_set_stage(metadata_paths)
                pipeline: list[dict[str, Any]] = [
                    {"$sort": {"_id": 1}},
                    {"$skip": skip},
                    {"$limit": limit},
                    set_stage,
                ]
                if exclude_tool_list:
                    pipeline.append({"$unset": "tool_list"})

                servers: dict[str, dict[str, Any]] = {}
                async for doc in collection.aggregate(pipeline):
                    path = doc.pop("_id")
                    doc["path"] = path
                    servers[path] = doc
                logger.info(
                    f"DocumentDB READ: Retrieved {len(servers)} servers via aggregation "
                    f"(skip={skip}, limit={limit}) from '{self._collection_name}'"
                )
                return servers
            except Exception as e:
                logger.warning(
                    "Metadata projection pipeline failed for servers, "
                    "falling back to full read + Python prune: %s",
                    e,
                )
                # Fall through to standard query below; apply Python projection after

        projection = {"tool_list": 0} if exclude_tool_list else None

        try:
            cursor = collection.find({}, projection).sort("_id", 1).skip(skip).limit(limit)
            servers = {}
            async for doc in cursor:
                path = doc.pop("_id")
                doc["path"] = path
                servers[path] = doc

            # If this is a fallback from a failed aggregation, apply Python projection
            if metadata_paths:
                for server_doc in servers.values():
                    server_doc["metadata"] = project_metadata(
                        server_doc.get("metadata"), metadata_paths
                    )

            logger.info(
                f"DocumentDB READ: Retrieved {len(servers)} servers (skip={skip}, limit={limit}) "
                f"from collection '{self._collection_name}'"
            )
            return servers
        except Exception as e:
            logger.error(f"Error listing paginated servers from DocumentDB: {e}", exc_info=True)
            return {}

    async def list_by_ids(
        self,
        paths: list[str],
    ) -> dict[str, dict[str, Any]]:
        """List servers whose _id is in the given set of paths.

        Only exact paths are matched, so version documents
        (``{path}:{version}``) are never returned.

        Args:
            paths: Exact server paths to fetch.

        Returns:
            Dictionary mapping server path to server info for found paths.
        """
        if not paths:
            return {}

        logger.debug(
            f"DocumentDB READ: Listing {len(paths)} servers by id "
            f"from collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        try:
            cursor = collection.find({"_id": {"$in": paths}})
            servers = {}
            async for doc in cursor:
                path = doc.pop("_id")
                doc["path"] = path
                servers[path] = doc
            logger.info(
                f"DocumentDB READ: Retrieved {len(servers)} of {len(paths)} requested servers "
                f"from collection '{self._collection_name}'"
            )
            return servers
        except Exception as e:
            logger.error(f"Error listing servers by ids from DocumentDB: {e}", exc_info=True)
            return {}

    async def list_by_source(
        self,
        source: str,
    ) -> dict[str, dict[str, Any]]:
        """List all servers from a specific federation source.

        Args:
            source: Federation source identifier (e.g., "anthropic")

        Returns:
            Dictionary mapping server path to server info
        """
        logger.debug(
            f"DocumentDB READ: Listing servers with source='{source}' from collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        try:
            cursor = collection.find({"source": source})
            servers = {}
            async for doc in cursor:
                path = doc.pop("_id")
                doc["path"] = path
                servers[path] = doc
            logger.info(
                f"DocumentDB READ: Retrieved {len(servers)} servers with source='{source}' from collection '{self._collection_name}'"
            )
            return servers
        except Exception as e:
            logger.error(
                f"Error listing servers by source '{source}' from DocumentDB: {e}", exc_info=True
            )
            return {}

    async def create(
        self,
        server_info: dict[str, Any],
    ) -> bool:
        """Create a new server."""
        path = server_info["path"]
        logger.debug(
            f"DocumentDB WRITE: Creating server '{server_info.get('server_name', 'unknown')}' at '{path}' in collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        server_info["registered_at"] = datetime.utcnow().isoformat()
        server_info["updated_at"] = datetime.utcnow().isoformat()
        server_info.setdefault("is_enabled", False)

        try:
            doc = {**server_info}
            doc["_id"] = path
            doc.pop("path", None)
            populate_normalized_identity_url(doc, ENTITY_TYPE_SERVER)

            await collection.insert_one(doc)
            logger.info(
                f"DocumentDB WRITE: Created server '{server_info['server_name']}' at '{path}'"
            )
            return True
        except DuplicateKeyError as exc:
            # Disambiguate id-collision from path-collision via the structured
            # key spec (#1276). An id collision here means two registrations
            # raced past the service-layer pre-check; surface it precisely.
            key_pattern = (exc.details or {}).get("keyPattern", {})
            if "id" in key_pattern:
                logger.warning(f"Server id '{server_info.get('id')}' already exists (race)")
                raise AssetIdConflictError(
                    asset_type="server", asset_id=server_info.get("id", "")
                ) from exc
            logger.error(f"Server path '{path}' already exists in DocumentDB")
            return False
        except Exception as e:
            logger.error(f"Failed to create server in DocumentDB: {e}", exc_info=True)
            return False

    async def find_by_id(
        self,
        asset_id: str,
    ) -> dict[str, Any] | None:
        """Indexed lookup by ``id`` (#1276). Overrides the scanning default."""
        if not asset_id:
            return None
        collection = await self._get_collection()
        return await find_doc_by_id(collection, asset_id)

    async def update(
        self,
        path: str,
        server_info: dict[str, Any],
        *,
        updated_fields: list[str] | None = None,
        expected_updated_at: str | None = None,
    ) -> bool:
        """Update an existing server.

        Args:
            path: Server path as used by callers (with or without a
                trailing slash).
            server_info: Full merged server dict (callers build this by
                layering their change over a fetched card). Only the
                fields named in ``updated_fields`` (plus ``updated_at``)
                are written, so concurrent writers touching other fields
                are not overwritten (#1716). When omitted, every field is
                written (legacy full-card behaviour).
            expected_updated_at: Optional ``updated_at`` value the caller
                read. When given, it participates in the same
                ``update_one`` filter as the ``_id`` match, so the
                compare-and-set is atomic: if another writer persisted a
                change since this caller read the card, the filter
                matches nothing and the update fails.

        Like :meth:`get`, a card stored under the slash variant of
        ``path`` is written through the variant that exists, so a read
        that found the card is never followed by a write that silently
        misses it. A revision miss on the exact card never falls back.
        """
        logger.debug(
            f"DocumentDB WRITE: Updating server at '{path}' in collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        server_info["updated_at"] = datetime.utcnow().isoformat()

        try:
            doc = {**server_info}
            doc.pop("path", None)
            if updated_fields is not None:
                field_set = set(updated_fields) | {"updated_at"}
                doc = {k: v for k, v in doc.items() if k in field_set}
            populate_normalized_identity_url(doc, ENTITY_TYPE_SERVER)
            unset_ops: dict[str, str] = {}
            # update() may carry no proxy_pass_url at all (a partial
            # patch that doesn't touch the URL); leave the existing
            # sidecar alone in that case. But if proxy_pass_url is
            # explicitly cleared, drop the sidecar so the sparse
            # index doesn't keep a stale value.
            if (
                NORMALIZED_IDENTITY_URL_FIELD not in doc
                and "proxy_pass_url" in doc
                and not doc.get("proxy_pass_url")
            ):
                unset_ops[NORMALIZED_IDENTITY_URL_FIELD] = ""

            update_spec: dict[str, dict[str, Any]] = {"$set": doc}
            if unset_ops:
                update_spec["$unset"] = unset_ops

            # Exact _id first, then its slash variant, each with the same
            # revision predicate; a miss on both fails the write.
            def _filter_for(id_value: str) -> dict[str, Any]:
                if expected_updated_at is None:
                    return {"_id": id_value}
                return {"_id": id_value, "updated_at": expected_updated_at}

            primary, *alternates = self._path_variants(path)
            result = await collection.update_one(_filter_for(primary), update_spec)
            if result.matched_count == 0 and alternates:
                if expected_updated_at is not None and await collection.find_one(
                    {"_id": primary}, {"_id": 1}
                ):
                    # The card exists with a moved revision: a lost race, never a
                    # variant miss. Writing another _id would retarget the write.
                    logger.info(f"Server at '{path}' revision mismatch; concurrent update won")
                    return False
                result = await collection.update_one(_filter_for(alternates[0]), update_spec)

            if result.matched_count == 0:
                if expected_updated_at is not None:
                    logger.info(
                        f"Server at '{path}' revision mismatch or missing; concurrent update won"
                    )
                else:
                    logger.error(f"Server at '{path}' not found in DocumentDB")
                return False

            logger.info(
                f"DocumentDB WRITE: Updated server '{server_info.get('server_name', 'unknown')}' at '{path}'"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to update server in DocumentDB: {e}", exc_info=True)
            return False

    async def delete(
        self,
        path: str,
    ) -> bool:
        """Delete a server."""
        logger.debug(
            f"DocumentDB DELETE: Deleting server at '{path}' from collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        try:
            # Match either slash variant, like get()/update().
            server_doc = await collection.find_one({"_id": {"$in": self._path_variants(path)}})
            if not server_doc:
                logger.error(f"Server at '{path}' not found in DocumentDB")
                return False

            server_name = server_doc.get("server_name", "Unknown")

            result = await collection.delete_one({"_id": {"$in": self._path_variants(path)}})

            if result.deleted_count == 0:
                logger.error(f"Failed to delete server at '{path}'")
                return False

            logger.info(f"DocumentDB DELETE: Deleted server '{server_name}' from '{path}'")
            return True
        except Exception as e:
            logger.error(f"Failed to delete server from DocumentDB: {e}", exc_info=True)
            return False

    async def delete_with_versions(
        self,
        path: str,
    ) -> int:
        """Delete a server and all its version documents.

        Deletes the active document at `path` and any inactive version
        documents with IDs matching `{path}:{version}`.

        Args:
            path: Server base path (e.g., "/context7")

        Returns:
            Number of documents deleted (0 if none found)
        """
        logger.debug(
            f"DocumentDB DELETE: Deleting server at '{path}' and all version documents "
            f"from collection '{self._collection_name}'"
        )
        collection = await self._get_collection()

        try:
            # Match the active document (exact path) and version documents (path:version).
            # The path is user-controlled (from the remove-server form field), so escape
            # regex metacharacters before interpolating; keep the ^ anchor and ":" separator
            # outside the escape so only literal path prefixes are matched.
            filter_query = {
                "$or": [
                    {"_id": path},
                    {"_id": {"$regex": f"^{re.escape(path)}:"}},
                ]
            }

            result = await collection.delete_many(filter_query)
            deleted_count = result.deleted_count

            if deleted_count == 0:
                logger.error(f"No documents found for server at '{path}'")
            else:
                logger.info(
                    f"DocumentDB DELETE: Deleted {deleted_count} document(s) "
                    f"for server at '{path}' (active + version documents)"
                )

            return deleted_count
        except Exception as e:
            logger.error(
                f"Failed to delete server and versions from DocumentDB: {e}",
                exc_info=True,
            )
            return 0

    async def get_state(
        self,
        path: str,
    ) -> bool:
        """Get server enabled/disabled state."""
        server_info = await self.get(path)
        if server_info:
            return server_info.get("is_enabled", False)
        return False

    async def get_all_states(self) -> dict[str, bool]:
        """Get enabled/disabled state for all servers in a single query."""
        collection = await self._get_collection()

        try:
            cursor = collection.find({}, {"_id": 1, "is_enabled": 1})
            states: dict[str, bool] = {}
            async for doc in cursor:
                server_path = doc.get("_id")
                if server_path:
                    states[server_path] = doc.get("is_enabled", False)
            return states
        except Exception as e:
            logger.error(f"Error getting all server states from DocumentDB: {e}", exc_info=True)
            return {}

    async def set_state(
        self,
        path: str,
        enabled: bool,
    ) -> bool:
        """Set server enabled/disabled state."""
        collection = await self._get_collection()

        try:
            # Match either slash variant, like get()/update().
            server_doc = await collection.find_one({"_id": {"$in": self._path_variants(path)}})
            if not server_doc:
                logger.error(f"Server at '{path}' not found in DocumentDB")
                return False

            server_name = server_doc.get("server_name", path)

            result = await collection.update_one(
                {"_id": {"$in": self._path_variants(path)}},
                {"$set": {"is_enabled": enabled, "updated_at": datetime.utcnow().isoformat()}},
            )

            if result.matched_count == 0:
                logger.error(f"Server at '{path}' not found")
                return False

            logger.info(f"Toggled '{server_name}' ({path}) to {enabled}")
            return True
        except Exception as e:
            logger.error(f"Failed to update server state in DocumentDB: {e}", exc_info=True)
            return False

    async def count(
        self,
        exclude_versions: bool = False,
    ) -> int:
        """Get total count of servers.

        Args:
            exclude_versions: When True, exclude version documents (``_id``
                containing ":") so the count reflects distinct servers only,
                matching the basis used by ``count_tools()``. Defaults to False
                to preserve the historical count of all documents.

        Returns:
            Total number of servers in the repository.
        """
        logger.debug(f"DocumentDB COUNT: Counting servers in collection '{self._collection_name}'")
        collection = await self._get_collection()

        query: dict[str, Any] = {"_id": {"$not": {"$regex": ":"}}} if exclude_versions else {}

        try:
            count = await collection.count_documents(query)
            logger.debug(f"DocumentDB COUNT: Found {count} servers")
            return count
        except Exception as e:
            logger.error(f"Error counting servers in DocumentDB: {e}", exc_info=True)
            return 0

    async def list_openapi_managed_paths(self) -> set[str]:
        """Paths of records an OpenAPI MCP server owns, read with one query."""
        collection = await self._get_collection()
        try:
            cursor = collection.find(
                {"metadata.openapi_server.slug": {"$exists": True}}, projection={"_id": 1}
            )
            return {doc["_id"] async for doc in cursor}
        except Exception as e:
            logger.error(
                f"Error listing OpenAPI MCP server records in DocumentDB: {e}", exc_info=True
            )
            raise

    async def count_tools(self) -> int:
        """Get the total number of tools exposed across all servers.

        Tools are embedded in each server document under ``tool_list``; there is
        no separate tools collection. This sums the list sizes in a single
        aggregation (no N+1 loads). Version documents (``_id`` containing ":")
        are excluded so tools are not double-counted across versions.

        Returns:
            Total number of tools across all current servers.
        """
        logger.debug(f"DocumentDB COUNT: Counting tools in collection '{self._collection_name}'")
        collection = await self._get_collection()

        pipeline: list[dict[str, Any]] = [
            {"$match": {"_id": {"$not": {"$regex": ":"}}}},
            {
                "$group": {
                    "_id": None,
                    "total": {"$sum": {"$size": {"$ifNull": ["$tool_list", []]}}},
                }
            },
        ]

        try:
            cursor = collection.aggregate(pipeline)
            docs = await cursor.to_list(length=1)
            total = docs[0]["total"] if docs else 0
            logger.debug(f"DocumentDB COUNT: Found {total} tools")
            return total
        except Exception as e:
            logger.error(f"Error counting tools in DocumentDB: {e}", exc_info=True)
            return 0

    async def update_field(
        self,
        path: str,
        field: str,
        value: Any,
    ) -> bool:
        """Update a single field on a document."""
        collection = await self._get_collection()
        # Match either slash variant, like get()/update().
        path_filter = {"_id": {"$in": self._path_variants(path)}}

        if value is None:
            result = await collection.update_one(
                path_filter,
                {"$unset": {field: ""}},
            )
        else:
            result = await collection.update_one(
                path_filter,
                {"$set": {field: value}},
            )

        return result.modified_count > 0

    @staticmethod
    def _path_variants(path: str) -> list[str]:
        """Both trailing-slash forms of a server path, the caller's form first.

        Server ``_id``s are stored inconsistently (e.g. ``/airegistry-tools/``),
        and callers may pass a bare name. Matching both forms in one query is
        equivalent to the alternate-path fallback in ``get``, without the
        second round trip.

        The caller's own spelling sorts first so a sequential resolver (``get``,
        ``update``) probes the most likely ``_id`` before its variant and wins
        deterministically when both documents exist; an ``$in`` filter ignores
        the order.
        """
        stem = "/" + path.strip("/")
        variants = [stem, stem + "/"]
        if path in variants:
            variants.remove(path)
            variants.insert(0, path)
        return variants

    async def get_tool_overrides(self, path: str) -> dict[str, Any]:
        """Get the raw tool_overrides map for a server ({} when unset)."""
        collection = await self._get_collection()
        doc = await collection.find_one(
            {"_id": {"$in": self._path_variants(path)}},
            {"tool_overrides": 1},
        )
        if not doc:
            return {}
        overrides = doc.get("tool_overrides") or {}
        return overrides if isinstance(overrides, dict) else {}

    async def get_blocked_tools(self, path: str) -> set[str]:
        """Get the set of currently blocked tool names for a server."""
        overrides = await self.get_tool_overrides(path)
        return {
            name
            for name, entry in overrides.items()
            if isinstance(entry, dict) and entry.get("blocked") is True
        }

    async def set_tool_override(
        self,
        path: str,
        tool_name: str,
        override: dict[str, Any],
    ) -> bool:
        """Set one tool's override entry. Returns False if the server is unknown."""
        collection = await self._get_collection()
        result = await collection.update_one(
            {"_id": {"$in": self._path_variants(path)}},
            {
                "$set": {
                    f"tool_overrides.{tool_name}": override,
                    "updated_at": datetime.utcnow().isoformat(),
                }
            },
        )
        if result.matched_count == 0:
            logger.error(f"Server at '{path}' not found in DocumentDB")
            return False
        return True

    async def replace_tool_overrides(
        self,
        path: str,
        overrides: dict[str, Any],
    ) -> bool:
        """Replace the whole tool_overrides map in one write (rescan reconciliation)."""
        collection = await self._get_collection()
        result = await collection.update_one(
            {"_id": {"$in": self._path_variants(path)}},
            {
                "$set": {
                    "tool_overrides": overrides,
                    "updated_at": datetime.utcnow().isoformat(),
                }
            },
        )
        if result.matched_count == 0:
            logger.error(f"Server at '{path}' not found in DocumentDB")
            return False
        return True

    async def find_with_filter(
        self,
        filter_dict: dict[str, Any],
        *,
        limit: int | None = None,
    ) -> dict[str, dict]:
        """Find documents matching a MongoDB-style filter."""
        collection = await self._get_collection()
        cursor = collection.find(filter_dict)
        if limit is not None:
            cursor = cursor.limit(limit)
        results = {}
        async for doc in cursor:
            doc_id = doc.pop("_id", None)
            if doc_id:
                results[doc_id] = doc
        return results

    async def find_by_identity_url(
        self,
        identity_url: str,
    ) -> dict[str, Any] | None:
        """Find a server whose ``proxy_pass_url`` normalizes to ``identity_url``.

        Indexed ``$eq`` lookup against the ``_identity_url_normalized``
        sidecar field, which write paths populate from
        ``proxy_pass_url`` at insert/update time. Single-document
        round trip; no full-collection scan.
        """
        collection = await self._get_collection()
        return await find_by_normalized_identity_url(collection, identity_url)

    async def set_owner_fields(
        self,
        path: str,
        expected: dict[str, Any],
        fields: dict[str, Any],
    ) -> bool:
        """Set owner fields on one record while it still matches ``expected``.

        Only ``fields`` are written; see ``_owner_writes``.
        """
        collection = await self._get_collection()
        return await set_owner_fields_if_unchanged(
            collection,
            self._collection_name,
            path,
            expected,
            fields,
        )
