"""Report, count and set the owner account ids of registry records.

Records created before owner account ids were recorded carry only an owner
name. ``OWNERSHIP_ID_MATCH_MODE`` decides how they are matched to their
owners. This module:

- counts them per entity type, logs the startup messages that tell an
  operator how many there are and what the mode does with them, and keeps the
  ``registry_records_without_owner_id`` gauge current;
- builds the admin ownership report, with an optional read-only check of the
  owner names against the identity provider's user list;
- previews and applies a bulk owner id for every legacy record one name
  covers, bound to the preview by a digest;
- sets the owner id of one record, or changes its owner;
- lists the records a username owns, for the delete-user response.

Reads are one query per collection. Writes go through each repository's
``set_owner_fields``, a compare-and-set of the owner fields only, so nothing is
re-embedded and no credential changes. The registry never writes, disables or
reassigns anything because of the identity provider check. Counting is advice,
never admission: a failure is logged and never stops the registry.
"""

import asyncio
import hashlib
import hmac
import logging
import re
from datetime import UTC, datetime
from enum import IntEnum
from typing import Any

from pydantic import BaseModel

from ..auth.ownership import (
    EXTERNAL_SOURCES,
    OWNER_ID_FIELD,
    OWNER_PROVIDER_FIELD,
    SYSTEM_OWNER_NAMES,
    IdMatchMode,
    OwnershipState,
    current_id_match_mode,
    is_external_record,
    name_match_allowed,
    ownership_state,
    record_owner_id,
)
from ..core.config import settings
from ..egress_auth.fallback_key import FALLBACK_KEY_PREFIX
from ..observability.meters import registry_records_without_owner_id
from ..repositories.documentdb.client import (
    get_collection_name,
    get_documentdb_client,
)
from ..repositories.factory import (
    get_agent_repository,
    get_custom_entity_repository,
    get_search_repository,
    get_server_repository,
    get_skill_repository,
    get_virtual_server_repository,
)
from ..schemas.ownership_models import (
    BulkApplyRecordResult,
    BulkApplyRequest,
    BulkApplyResponse,
    BulkOwnerRequest,
    BulkPreviewResponse,
    ChangeOwnerRequest,
    OwnedAsset,
    OwnershipReport,
    OwnershipReportRow,
    OwnerUpdateResponse,
    PreviewRecord,
    SetOwnerIdRequest,
    UserCheckValue,
)
from ..utils.iam_manager import get_iam_manager
from ..utils.path_utils import normalize_skill_path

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

# Most records the report reads from one collection.
REPORT_MAX_RECORDS_PER_COLLECTION: int = 10000

# Most records one bulk apply writes.
MAX_BULK_RECORDS: int = 1000

# Most candidate records a bulk preview reads from one collection.
MAX_BULK_SCAN_PER_COLLECTION: int = 10000

# Most users the optional identity provider check reads. A listing of exactly
# this many proves nothing about absence, so the check reports "unavailable".
USER_CHECK_MAX_USERS: int = 5000

# Providers whose IAM manager can list users.
USER_CHECK_PROVIDERS: frozenset[str] = frozenset({"keycloak", "entra", "okta", "auth0", "cognito"})

# Most records listed for one deleted user.
MAX_OWNED_ASSETS: int = 1000

USER_CHECK_NOT_CHECKED: UserCheckValue = "not_checked"
USER_CHECK_PRESENT: UserCheckValue = "present"
USER_CHECK_MISSING: UserCheckValue = "missing"
USER_CHECK_UNAVAILABLE: UserCheckValue = "unavailable"

PROVIDER_NOTE: str = (
    "Owner names do not say which identity provider issued them. Where more than "
    "one login provider is enabled, confirm each row's provider before setting an "
    "owner id."
)
USER_CHECK_NOTE: str = (
    "The user check only reads the identity provider and changes nothing. A "
    "missing user can also mean the account was renamed, or that it signs in "
    "through a provider other than AUTH_PROVIDER."
)
BULK_WARNING: str = (
    "Every record above will belong to this account. If the name may have belonged "
    "to someone else before, set registered_before to when this account was created."
)
SET_CHANGED_DETAIL: str = "The set of records changed since the preview. Preview again."
EXTERNAL_RECORD_DETAIL: str = (
    "Records copied from a peer registry or an outside catalog have no local owner."
)
HAS_OWNER_ID_DETAIL: str = "The record already has an owner id. Use change owner instead."
RECORD_CHANGED_DETAIL: str = "The record changed while it was being updated. Reload and retry."


class OwnerRiskRank(IntEnum):
    """Order in which an admin should confirm legacy owners. Lower first."""

    USER_MISSING = 1
    SHORT_NAME = 2
    EMAIL_CHECK = 3
    EMAIL = 4
    NOT_LEGACY = 9


# Why each state outside legacy needs no confirmation.
STATE_REASONS: dict[OwnershipState, str] = {
    OwnershipState.VERIFIED: "owner account id set",
    OwnershipState.FEDERATED: "copy from a peer registry or an outside catalog; no local owner",
    OwnershipState.UNOWNED: "no owner name and no owner account id; only admins can change it",
}

RISK_REASONS: dict[OwnerRiskRank, str] = {
    OwnerRiskRank.USER_MISSING: (
        "no user with this name in the identity provider; a later account can take the name"
    ),
    OwnerRiskRank.SHORT_NAME: "plain login name; a later account can hold it",
    OwnerRiskRank.EMAIL_CHECK: (
        "email-shaped name on Cognito, where a user may be able to change their own email"
    ),
    OwnerRiskRank.EMAIL: "email-shaped name",
}


class OwnershipError(Exception):
    """An ownership request that cannot be carried out, with its HTTP status."""

    def __init__(
        self,
        status_code: int,
        detail: str,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _EntityAdapter(BaseModel):
    """How the ownership service reads and writes one asset type."""

    entity_type: str
    base_collection: str
    name_field: str
    owner_id_field: str = OWNER_ID_FIELD
    owner_provider_field: str = OWNER_PROVIDER_FIELD
    created_at_field: str
    display_name_field: str
    # Where the search document keeps owner fields: "" for top-level fields,
    # "metadata." when it nests the record, None when it has no search document.
    search_prefix: str | None = None
    writable: bool = True


_ADAPTERS: dict[str, _EntityAdapter] = {
    "server": _EntityAdapter(
        entity_type="server",
        base_collection="mcp_servers",
        name_field="registered_by",
        created_at_field="registered_at",
        display_name_field="server_name",
        search_prefix="metadata.",
    ),
    "agent": _EntityAdapter(
        entity_type="agent",
        base_collection="mcp_agents",
        name_field="registered_by",
        created_at_field="registered_at",
        display_name_field="name",
        search_prefix="metadata.",
    ),
    "skill": _EntityAdapter(
        entity_type="skill",
        base_collection="agent_skills",
        name_field="owner",
        created_at_field="created_at",
        display_name_field="name",
        search_prefix="",
    ),
    "custom_entity": _EntityAdapter(
        entity_type="custom_entity",
        base_collection="mcp_custom_entities",
        name_field="owner",
        created_at_field="created_at",
        display_name_field="name",
        search_prefix="",
    ),
    "virtual_server": _EntityAdapter(
        entity_type="virtual_server",
        base_collection="virtual_servers",
        name_field="created_by",
        created_at_field="created_at",
        display_name_field="server_name",
        search_prefix="metadata.",
    ),
    "agent_batch_job": _EntityAdapter(
        entity_type="agent_batch_job",
        base_collection="mcp_agent_batch_jobs",
        name_field="submitted_by",
        owner_id_field="submitter_owner_id",
        owner_provider_field="submitter_owner_provider",
        created_at_field="submitted_at",
        display_name_field="job_id",
        writable=False,
    ),
}

WRITABLE_ENTITY_TYPES: tuple[str, ...] = tuple(
    name for name, adapter in _ADAPTERS.items() if adapter.writable
)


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
        message += f" The default becomes strict no earlier than {STRICT_DEFAULT_RELEASE}."
    message += " Run the ownership report and set owner ids; see docs/asset-ownership.md"
    return message


async def _refresh_loop() -> None:
    """Recount at a fixed interval so the gauge stays current."""
    while True:
        await asyncio.sleep(COUNT_REFRESH_INTERVAL_SECONDS)
        await _count_or_none()


def _adapter(
    entity_type: str,
) -> _EntityAdapter:
    """Return the adapter of an entity type.

    Raises:
        OwnershipError: 422 for an unknown entity type.
    """
    adapter = _ADAPTERS.get(entity_type)
    if adapter is None:
        raise OwnershipError(422, f"Unknown entity type: {entity_type}")
    return adapter


def _writable_adapter(
    entity_type: str,
) -> _EntityAdapter:
    """Return the adapter of an entity type whose owner an admin can set.

    Raises:
        OwnershipError: 422 for an unknown or read-only entity type.
    """
    adapter = _adapter(entity_type)
    if not adapter.writable:
        raise OwnershipError(422, f"The owner of a {entity_type} cannot be set")
    return adapter


def _repository_for(
    entity_type: str,
) -> Any:
    """Return the repository that writes records of an entity type."""
    getters = {
        "server": get_server_repository,
        "agent": get_agent_repository,
        "skill": get_skill_repository,
        "custom_entity": get_custom_entity_repository,
        "virtual_server": get_virtual_server_repository,
    }
    return getters[entity_type]()


def _to_utc(
    value: object,
) -> datetime | None:
    """Read a stored timestamp (a datetime or an ISO string) as UTC.

    Servers store ``registered_at`` as a naive ISO string, other types as a
    datetime or an ISO string with a zone. A naive value is UTC. Anything
    unreadable is None, which a bulk cutoff treats as "no timestamp".
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _text_or_none(
    value: object,
) -> str | None:
    """Return a non-empty string, else None."""
    if isinstance(value, str) and value:
        return value
    return None


def _record_view(
    adapter: _EntityAdapter,
    doc: dict[str, Any],
) -> dict[str, Any]:
    """Map a stored document onto the fields the ownership helpers read."""
    return {
        OWNER_ID_FIELD: doc.get(adapter.owner_id_field),
        adapter.name_field: doc.get(adapter.name_field),
        "sync_metadata": doc.get("sync_metadata"),
        "source": doc.get("source"),
    }


def _projection(
    adapter: _EntityAdapter,
) -> dict[str, int]:
    """The fields the ownership service reads from a record."""
    fields = {
        adapter.name_field,
        adapter.owner_id_field,
        adapter.owner_provider_field,
        adapter.created_at_field,
        adapter.display_name_field,
        "sync_metadata",
        "source",
        "is_enabled",
        "metadata.openapi_server",
    }
    return dict.fromkeys(sorted(fields), 1)


async def _collection(
    adapter: _EntityAdapter,
) -> Any:
    """Return the collection of an entity type."""
    db = await get_documentdb_client()
    return db[get_collection_name(adapter.base_collection)]


async def _find_docs(
    adapter: _EntityAdapter,
    query: dict[str, Any],
    limit: int,
) -> list[dict[str, Any]]:
    """Read up to ``limit`` records matching ``query``, ordered by ``_id``."""
    collection = await _collection(adapter)
    cursor = collection.find(query, _projection(adapter)).sort("_id", 1).limit(limit)
    return await cursor.to_list(length=limit)


def _legacy_name_query(
    adapter: _EntityAdapter,
    owner_name: str | None,
) -> dict[str, Any]:
    """The local records with no owner id whose owner name is exactly ``owner_name``.

    A None name matches records with no owner name at all.
    """
    clauses = list(_without_owner_id_filter()["$and"])
    clauses.append({adapter.name_field: owner_name})
    return {"$and": clauses}


def _legacy_rank(
    owner_name: str,
    user_check: str,
) -> OwnerRiskRank:
    """Rank a legacy record by how likely its owner name is to be reused."""
    if user_check == USER_CHECK_MISSING:
        return OwnerRiskRank.USER_MISSING
    if "@" not in owner_name:
        return OwnerRiskRank.SHORT_NAME
    if settings.auth_provider.lower() == "cognito":
        return OwnerRiskRank.EMAIL_CHECK
    return OwnerRiskRank.EMAIL


def _report_row(
    adapter: _EntityAdapter,
    doc: dict[str, Any],
) -> OwnershipReportRow:
    """Build one report row; legacy rows are ranked later by ``_rank_row``."""
    state = ownership_state(_record_view(adapter, doc))
    is_enabled = doc.get("is_enabled")
    return OwnershipReportRow(
        entity_type=adapter.entity_type,
        path=str(doc.get("_id")),
        display_name=_text_or_none(doc.get(adapter.display_name_field)),
        owner_name=_text_or_none(doc.get(adapter.name_field)),
        owner_id=_text_or_none(doc.get(adapter.owner_id_field)),
        owner_provider=_text_or_none(doc.get(adapter.owner_provider_field)),
        registered_at=_to_utc(doc.get(adapter.created_at_field)),
        state=state.value,
        risk_rank=int(OwnerRiskRank.NOT_LEGACY),
        risk_reason=STATE_REASONS.get(state, ""),
        is_enabled=is_enabled if isinstance(is_enabled, bool) else None,
    )


def _rank_row(
    row: OwnershipReportRow,
    check_users: bool,
    known_names: set[str] | None,
) -> None:
    """Fill in a legacy row's user check, rank and reason, in place."""
    if row.state != OwnershipState.LEGACY.value:
        return
    if check_users:
        if known_names is None:
            row.user_check = USER_CHECK_UNAVAILABLE
        elif row.owner_name in known_names:
            row.user_check = USER_CHECK_PRESENT
        else:
            row.user_check = USER_CHECK_MISSING
    rank = _legacy_rank(row.owner_name or "", row.user_check)
    row.risk_rank = int(rank)
    row.risk_reason = RISK_REASONS[rank]


def _report_sort_key(
    row: OwnershipReportRow,
) -> tuple[Any, ...]:
    """Sort by rank, then owner name, then registration time (unknown last)."""
    registered_at = row.registered_at
    return (
        row.risk_rank,
        row.owner_name or "",
        registered_at is None,
        registered_at or datetime.min.replace(tzinfo=UTC),
        row.entity_type,
        row.path,
    )


async def _report_rows(
    entity_type: str | None,
) -> list[OwnershipReportRow]:
    """Read every record of the requested types as report rows."""
    entity_types = [entity_type] if entity_type else list(_ADAPTERS)
    rows: list[OwnershipReportRow] = []
    for name in entity_types:
        adapter = _adapter(name)
        # Version documents of a server are copies, not records of their own.
        query = {"_id": {"$not": {"$regex": ":"}}}
        docs = await _find_docs(adapter, query, REPORT_MAX_RECORDS_PER_COLLECTION)
        if len(docs) >= REPORT_MAX_RECORDS_PER_COLLECTION:
            logger.warning(
                "Ownership report read only the first %d %s records",
                REPORT_MAX_RECORDS_PER_COLLECTION,
                name,
            )
        rows.extend(_report_row(adapter, doc) for doc in docs)
    return rows


async def _known_names() -> tuple[set[str] | None, str | None]:
    """Read login names and emails from the identity provider, for the report.

    The one identity provider call the ownership service makes, and only a
    read. Returns None and a note when the provider has no user listing, the
    call fails, or the listing is at its limit (so absence proves nothing).
    """
    provider = settings.auth_provider.lower()
    if provider not in USER_CHECK_PROVIDERS:
        return None, f"AUTH_PROVIDER={provider} has no user listing; the user check is unavailable."
    try:
        users = await get_iam_manager().list_users(
            max_results=USER_CHECK_MAX_USERS,
            include_groups=False,
        )
    except NotImplementedError:
        return None, f"AUTH_PROVIDER={provider} has no user listing; the user check is unavailable."
    except Exception as exc:
        logger.error("Ownership report could not list users: %s", type(exc).__name__)
        return (
            None,
            "The identity provider's user list could not be read; the check is unavailable.",
        )
    if len(users) >= USER_CHECK_MAX_USERS:
        return None, (
            f"The identity provider returned {USER_CHECK_MAX_USERS} users, the most one "
            "check reads, so a missing user cannot be told apart; the check is unavailable."
        )
    names: set[str] = set()
    for user in users:
        for key in ("username", "email"):
            value = user.get(key)
            if isinstance(value, str) and value:
                names.add(value)
    return names, None


def _mode_note(
    mode: IdMatchMode,
    total: int | None,
) -> str:
    """Say how many records have no owner id and what the mode does with them."""
    if total is None:
        return (
            "The records without an owner id could not be counted. In this mode "
            f"{LEGACY_OWNER_MESSAGES[mode]}."
        )
    if total == 0:
        return "Every record has an owner id."
    note = f"{total} records have no owner_id; {LEGACY_OWNER_MESSAGES[mode]}."
    if mode != IdMatchMode.STRICT:
        note += (
            f" In strict mode {LEGACY_OWNER_MESSAGES[IdMatchMode.STRICT]}."
            f" The default becomes strict no earlier than {STRICT_DEFAULT_RELEASE}."
        )
    return note


def _preview_digest(
    request: BulkOwnerRequest,
    records: list[PreviewRecord],
) -> str:
    """Digest of exactly what apply will write."""
    cutoff = request.registered_before
    lines = [
        request.owner_name,
        request.owner_id,
        request.owner_provider or "",
        cutoff.astimezone(UTC).isoformat() if cutoff else "",
    ]
    for record in sorted(records, key=lambda r: (r.entity_type, r.path)):
        lines.append(f"{record.entity_type}\t{record.path}")
    return "sha256:" + hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


async def _bulk_candidates(
    request: BulkOwnerRequest,
) -> list[PreviewRecord]:
    """Every local legacy record whose owner name is exactly the request's name.

    Raises:
        OwnershipError: 400 when one collection holds more candidates than a
            preview reads.
    """
    entity_types = list(dict.fromkeys(request.entity_types or WRITABLE_ENTITY_TYPES))
    candidates: list[PreviewRecord] = []
    for entity_type in entity_types:
        adapter = _writable_adapter(entity_type)
        query = _legacy_name_query(adapter, request.owner_name)
        docs = await _find_docs(adapter, query, MAX_BULK_SCAN_PER_COLLECTION + 1)
        if len(docs) > MAX_BULK_SCAN_PER_COLLECTION:
            raise OwnershipError(400, f"Too many {entity_type} records match; narrow the request")
        for doc in docs:
            if ownership_state(_record_view(adapter, doc)) != OwnershipState.LEGACY:
                continue
            candidates.append(
                PreviewRecord(
                    entity_type=entity_type,
                    path=str(doc["_id"]),
                    registered_at=_to_utc(doc.get(adapter.created_at_field)),
                )
            )
    return candidates


def _split_by_cutoff(
    candidates: list[PreviewRecord],
    cutoff: datetime | None,
) -> tuple[list[PreviewRecord], list[PreviewRecord], list[PreviewRecord]]:
    """Split candidates into (records, excluded_newer, excluded_no_timestamp).

    Without a cutoff every candidate is a record. With one, a record with no
    readable registration time is never included.
    """
    if cutoff is None:
        return candidates, [], []
    records: list[PreviewRecord] = []
    newer: list[PreviewRecord] = []
    no_timestamp: list[PreviewRecord] = []
    for candidate in candidates:
        if candidate.registered_at is None:
            no_timestamp.append(candidate)
        elif candidate.registered_at >= cutoff:
            newer.append(candidate)
        else:
            records.append(candidate)
    return records, newer, no_timestamp


def _openapi_slug(
    doc: dict[str, Any],
) -> str | None:
    """Return the OpenAPI MCP server slug of a server record that has one."""
    metadata = doc.get("metadata")
    if not isinstance(metadata, dict):
        return None
    marker = metadata.get("openapi_server")
    if not isinstance(marker, dict):
        return None
    return _text_or_none(marker.get("slug"))


async def _sync_after_write(
    adapter: _EntityAdapter,
    doc: dict[str, Any],
    fields: dict[str, Any],
) -> None:
    """Copy written owner fields to the search document and the OpenAPI record.

    Neither copy re-embeds anything. A failure is logged: the record itself
    already holds the new owner, which is what every owner check reads.
    """
    path = str(doc["_id"])
    if adapter.search_prefix is not None:
        search_fields = {adapter.search_prefix + key: value for key, value in fields.items()}
        try:
            await get_search_repository().set_owner_fields(path, search_fields)
        except Exception as exc:
            logger.error("Could not copy owner fields to the search entry of %s: %s", path, exc)
    slug = _openapi_slug(doc) if adapter.entity_type == "server" else None
    if slug is None:
        return
    from . import openapi_server_service

    try:
        await openapi_server_service.set_owner_fields(
            slug,
            fields[OWNER_ID_FIELD],
            fields.get(OWNER_PROVIDER_FIELD),
            fields.get(adapter.name_field),
        )
    except Exception as exc:
        logger.error("Could not copy owner fields to OpenAPI MCP server '%s': %s", slug, exc)


def _clear_listing_cache() -> None:
    """Drop the tool access listing cache, which carries owner fields."""
    from . import tool_access_service

    tool_access_service.clear_cache()


def _id_candidates(
    entity_type: str,
    path: str,
) -> list[str]:
    """Stored ``_id`` forms a path from a URL may refer to, most likely first."""
    exact = path if path.startswith("/") else "/" + path
    stem = "/" + path.strip("/")
    candidates = [exact, stem, stem + "/"]
    if entity_type == "skill":
        candidates.append(normalize_skill_path(path))
    return [candidate for candidate in dict.fromkeys(candidates) if ":" not in candidate]


async def _load_record(
    adapter: _EntityAdapter,
    path: str,
) -> dict[str, Any]:
    """Read one record by path.

    Raises:
        OwnershipError: 404 when no record has that path.
    """
    collection = await _collection(adapter)
    for candidate in _id_candidates(adapter.entity_type, path):
        doc = await collection.find_one({"_id": candidate}, _projection(adapter))
        if doc:
            return doc
    raise OwnershipError(404, f"No {adapter.entity_type} found at {path}")


def _require_local(
    adapter: _EntityAdapter,
    doc: dict[str, Any],
) -> None:
    """Refuse a peer or catalog copy.

    Raises:
        OwnershipError: 409 for an external record.
    """
    if is_external_record(_record_view(adapter, doc)):
        raise OwnershipError(409, EXTERNAL_RECORD_DETAIL)


async def _write_one(
    adapter: _EntityAdapter,
    doc: dict[str, Any],
    expected: dict[str, Any],
    fields: dict[str, Any],
) -> bool:
    """Compare-and-set the owner fields of one record, then copy them on."""
    repository = _repository_for(adapter.entity_type)
    written = await repository.set_owner_fields(str(doc["_id"]), expected, fields)
    if written:
        await _sync_after_write(adapter, doc, fields)
    return written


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


async def build_ownership_report(
    entity_type: str | None = None,
    state: str | None = None,
    check_users: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> OwnershipReport:
    """Build the admin ownership report.

    Reads one bounded query per collection, ranks legacy records by how
    likely their owner name is to be reused, sorts by rank, then owner name,
    then registration time, and returns one page. With ``check_users`` the
    owner names of legacy records are compared with the identity provider's
    user list; that read changes nothing.

    Args:
        entity_type: Only this entity type, or every type when None.
        state: Only rows in this ownership state, or every state when None.
        check_users: Compare legacy owner names with the identity provider.
        limit: Page size.
        offset: Rows to skip.

    Returns:
        The report.

    Raises:
        OwnershipError: 422 for an unknown entity type.
    """
    if entity_type:
        _adapter(entity_type)
    rows = await _report_rows(entity_type)
    notes = [PROVIDER_NOTE]
    known_names: set[str] | None = None
    if check_users:
        known_names, unavailable_note = await _known_names()
        notes.append(unavailable_note or USER_CHECK_NOTE)
    for row in rows:
        _rank_row(row, check_users, known_names)
    if state:
        rows = [row for row in rows if row.state == state]
    rows.sort(key=_report_sort_key)
    mode = current_id_match_mode()
    counts = await _count_or_none()
    total_without_id = sum(counts.values()) if counts is not None else None
    logger.info(
        "Ownership report: %d rows (entity_type=%s state=%s check_users=%s)",
        len(rows),
        entity_type,
        state,
        check_users,
    )
    return OwnershipReport(
        id_match_mode=mode.value,
        records_without_owner_id=total_without_id,
        mode_note=_mode_note(mode, total_without_id),
        auth_provider=settings.auth_provider,
        user_check_provider_supported=settings.auth_provider.lower() in USER_CHECK_PROVIDERS,
        notes=notes,
        total=len(rows),
        limit=limit,
        offset=offset,
        items=rows[offset : offset + limit],
    )


async def preview_bulk_owner(
    request: BulkOwnerRequest,
) -> BulkPreviewResponse:
    """List the records a bulk owner request would cover, and write nothing.

    Candidates are local records with no owner id whose owner name equals
    ``owner_name`` exactly. With ``registered_before``, newer records and
    records with no readable registration time are listed apart and are not
    covered. Ratings are never touched.

    Args:
        request: The owner name, the account to assign, and the filters.

    Returns:
        The covered records, the excluded ones, and the digest apply needs.

    Raises:
        OwnershipError: 400 when more than ``MAX_BULK_RECORDS`` records match.
    """
    candidates = await _bulk_candidates(request)
    records, newer, no_timestamp = _split_by_cutoff(candidates, request.registered_before)
    if len(records) > MAX_BULK_RECORDS:
        raise OwnershipError(
            400,
            f"{len(records)} records match, more than the {MAX_BULK_RECORDS} one request "
            "may change; narrow it with entity_types or registered_before",
        )
    logger.info(
        "Ownership bulk preview for owner name %s: %d records, %d newer, %d without a timestamp",
        request.owner_name,
        len(records),
        len(newer),
        len(no_timestamp),
    )
    return BulkPreviewResponse(
        owner_name=request.owner_name,
        owner_id=request.owner_id,
        owner_provider=request.owner_provider,
        registered_before=request.registered_before,
        records=records,
        excluded_newer=newer,
        excluded_no_timestamp=no_timestamp,
        digest=_preview_digest(request, records),
        warning=BULK_WARNING,
    )


async def apply_bulk_owner(
    request: BulkApplyRequest,
    admin_username: str,
) -> BulkApplyResponse:
    """Set the account as owner of exactly the records the preview listed.

    The set is recomputed with the preview's query and digest function; a
    different digest refuses the whole request and writes nothing. Each record
    is then written only while it still has no owner id and the same owner
    name, so a record an admin assigned in between is reported as
    ``skipped_changed``.

    Args:
        request: The preview request plus its digest and a reason.
        admin_username: The admin making the change, for the log.

    Returns:
        Per-record results.

    Raises:
        OwnershipError: 409 when the set changed since the preview.
    """
    preview = await preview_bulk_owner(request)
    if not hmac.compare_digest(preview.digest, request.digest):
        logger.info("Ownership bulk apply for %s refused: the set changed", request.owner_name)
        raise OwnershipError(409, SET_CHANGED_DETAIL)
    fields = {OWNER_ID_FIELD: request.owner_id, OWNER_PROVIDER_FIELD: request.owner_provider}
    results: list[BulkApplyRecordResult] = []
    for record in preview.records:
        adapter = _ADAPTERS[record.entity_type]
        try:
            doc = await _load_record(adapter, record.path)
        except OwnershipError:
            doc = None
        expected = _legacy_name_query(adapter, request.owner_name)
        written = doc is not None and await _write_one(adapter, doc, expected, fields)
        outcome = "applied" if written else "skipped_changed"
        results.append(
            BulkApplyRecordResult(entity_type=record.entity_type, path=record.path, result=outcome)
        )
    _clear_listing_cache()
    applied = sum(1 for result in results if result.result == "applied")
    logger.warning(
        "Owner set in bulk by %s for owner name %s: %d applied, %d skipped; reason: %s",
        admin_username,
        request.owner_name,
        applied,
        len(results) - applied,
        request.reason,
    )
    return BulkApplyResponse(
        owner_name=request.owner_name,
        owner_provider=request.owner_provider,
        applied=applied,
        skipped_changed=len(results) - applied,
        results=results,
    )


async def set_record_owner_id(
    entity_type: str,
    path: str,
    request: SetOwnerIdRequest,
    admin_username: str,
) -> OwnerUpdateResponse:
    """Set the owner id of one record that has none, keeping its owner name.

    Args:
        entity_type: The record's entity type.
        path: The record's path.
        request: The account id, provider and reason.
        admin_username: The admin making the change, for the log.

    Returns:
        The record's owner fields after the change.

    Raises:
        OwnershipError: 404 for an unknown record; 409 for a peer or catalog
            copy, a record that already has an owner id, or a record that
            changed during the write.
    """
    adapter = _writable_adapter(entity_type)
    doc = await _load_record(adapter, path)
    _require_local(adapter, doc)
    if record_owner_id(_record_view(adapter, doc)):
        raise OwnershipError(409, HAS_OWNER_ID_DETAIL)
    owner_name = doc.get(adapter.name_field)
    expected = _legacy_name_query(adapter, owner_name)
    fields = {OWNER_ID_FIELD: request.owner_id, OWNER_PROVIDER_FIELD: request.owner_provider}
    if not await _write_one(adapter, doc, expected, fields):
        raise OwnershipError(409, RECORD_CHANGED_DETAIL)
    _clear_listing_cache()
    logger.warning(
        "Owner id set on %s %s by %s; reason: %s",
        entity_type,
        doc["_id"],
        admin_username,
        request.reason,
    )
    return OwnerUpdateResponse(
        entity_type=entity_type,
        path=str(doc["_id"]),
        owner_name=_text_or_none(owner_name),
        owner_id=request.owner_id,
        owner_provider=request.owner_provider,
        previous_owner_name=_text_or_none(owner_name),
        previous_owner_id=_text_or_none(doc.get(adapter.owner_id_field)),
    )


async def change_record_owner(
    entity_type: str,
    path: str,
    request: ChangeOwnerRequest,
    admin_username: str,
) -> OwnerUpdateResponse:
    """Give one local record to another account: id, provider and name.

    Args:
        entity_type: The record's entity type.
        path: The record's path.
        request: The new owner's account id, provider and name, and a reason.
        admin_username: The admin making the change, for the log.

    Returns:
        The record's owner fields before and after the change.

    Raises:
        OwnershipError: 404 for an unknown record; 409 for a peer or catalog
            copy, or a record whose owner changed during the write.
    """
    adapter = _writable_adapter(entity_type)
    doc = await _load_record(adapter, path)
    _require_local(adapter, doc)
    previous_name = doc.get(adapter.name_field)
    previous_id = doc.get(adapter.owner_id_field)
    expected = {adapter.owner_id_field: previous_id, adapter.name_field: previous_name}
    fields = {
        OWNER_ID_FIELD: request.owner_id,
        OWNER_PROVIDER_FIELD: request.owner_provider,
        adapter.name_field: request.owner_name,
    }
    if not await _write_one(adapter, doc, expected, fields):
        raise OwnershipError(409, RECORD_CHANGED_DETAIL)
    _clear_listing_cache()
    logger.warning(
        "Owner of %s %s changed by %s to owner name %s; reason: %s",
        entity_type,
        doc["_id"],
        admin_username,
        request.owner_name,
        request.reason,
    )
    return OwnerUpdateResponse(
        entity_type=entity_type,
        path=str(doc["_id"]),
        owner_name=request.owner_name,
        owner_id=request.owner_id,
        owner_provider=request.owner_provider,
        previous_owner_name=_text_or_none(previous_name),
        previous_owner_id=_text_or_none(previous_id),
    )


async def assets_owned_by_name(
    username: str,
) -> list[OwnedAsset]:
    """List the local records a username owns, for the delete-user response.

    A record whose owner name equals ``username`` and that has an owner id is
    listed in every mode; its ``owner_id`` lets the admin tell it apart from a
    record of another account with the same name. A record with no owner id is
    listed only in ``legacy`` and ``warn``, the modes in which the name still
    owns it. Peer and catalog copies are never listed.

    Args:
        username: The deleted user's login name, matched exactly.

    Returns:
        The records, sorted by entity type and path.
    """
    include_legacy = name_match_allowed()
    owned: list[OwnedAsset] = []
    for entity_type in WRITABLE_ENTITY_TYPES:
        adapter = _ADAPTERS[entity_type]
        query = {adapter.name_field: username, "_id": {"$not": {"$regex": ":"}}}
        for doc in await _find_docs(adapter, query, MAX_OWNED_ASSETS):
            state = ownership_state(_record_view(adapter, doc))
            if state == OwnershipState.FEDERATED:
                continue
            if state == OwnershipState.LEGACY and not include_legacy:
                continue
            is_enabled = doc.get("is_enabled")
            owned.append(
                OwnedAsset(
                    entity_type=entity_type,
                    path=str(doc["_id"]),
                    display_name=_text_or_none(doc.get(adapter.display_name_field)),
                    state=state.value,
                    owner_id=_text_or_none(doc.get(adapter.owner_id_field)),
                    is_enabled=is_enabled if isinstance(is_enabled, bool) else None,
                )
            )
    return owned
