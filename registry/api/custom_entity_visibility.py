"""
Visibility + authorization helpers for custom entity records.

These are security-relevant: ``_build_visibility_filter`` (the list/count
Mongo predicate) and ``_user_can_view`` (its single-record Python twin) MUST
stay in lockstep — a record visible in the list but 404 on single-fetch (or
vice-versa) is the bug class they guard against. Custom entities deliberately
filter visibility IN the Mongo query (unlike the three default types which
filter post-fetch), because that is the only approach that delivers an
accurate ``total_count`` AND stays index-covered by ``{entity_type:1, visibility:1}``.
"""

from typing import Any

from fastapi import HTTPException

from ..auth.ownership import (
    is_owner,
    is_owner_or_admin,
    owner_query_clauses,
)
from ..schemas.custom_entity_models import CustomEntityRecord
from ..services.visibility import can_skip_read_visibility


def _private_owner_clauses(
    user_context: dict,
) -> list[dict[str, Any]]:
    """The ``$or`` clauses that admit the caller's own private records.

    ``registry.auth.ownership.owner_query_clauses`` builds the owner half (by
    account id, and by owner name for records with no ``owner_id`` outside
    ``strict``); each clause here adds ``visibility: private``.
    """
    clauses = []
    for owner_clause in owner_query_clauses("owner", user_context):
        clauses.append({"visibility": "private", **owner_clause})
    return clauses


def _build_visibility_filter(
    user_context: dict,
) -> dict[str, Any] | None:
    """Mongo predicate restricting a list/count to records the caller may see.

    Returns None for admins (no restriction). Composed with
    ``{"entity_type": type}`` by the repo via ``query.update()``; safe because
    this dict has no top-level ``entity_type`` key, so it never clobbers the
    type discriminator.
    """
    # Admins and view_all holders (issue #2099) see every record. This filter
    # only serves the list/count read path (CustomEntityService.list_records).
    if can_skip_read_visibility(user_context):
        return None
    groups = user_context.get("groups", []) or []
    clauses: list[dict[str, Any]] = [{"visibility": "public"}]
    clauses.extend(_private_owner_clauses(user_context))
    clauses.append({"visibility": "group-restricted", "allowed_groups": {"$in": groups}})
    return {"$or": clauses}


def report_name_matched_records(
    records: list[CustomEntityRecord],
    user_context: dict,
) -> None:
    """Report the private records a list returned by owner name alone.

    The database applies the name clause of ``_build_visibility_filter``, so
    the warn-mode log and metric cannot fire inside it. This runs the same
    rule over the returned private records that have no ``owner_id``, which
    logs and counts each name match in ``warn`` and does nothing otherwise.

    Args:
        records: The records the list query returned.
        user_context: The caller's user context.
    """
    if can_skip_read_visibility(user_context):
        return
    for record in records:
        if record.visibility != "private" or record.owner_id is not None:
            continue
        is_owner(record, user_context, entity_type="custom_entity", action="read")


def _user_can_read_record(
    record: CustomEntityRecord,
    user_context: dict,
) -> bool:
    """Single-record check for READ paths (get, get rating).

    Admins and view_all holders (issue #2099) may read every record; everyone
    else gets exactly ``_user_can_view``. Lockstep with
    ``_build_visibility_filter``, which applies the same bypass.
    """
    if can_skip_read_visibility(user_context):
        return True
    return _user_can_view(record, user_context)


def _user_can_view(
    record: CustomEntityRecord,
    user_context: dict,
) -> bool:
    """Single-record READ analogue of ``_build_visibility_filter``.

    Same public / private-owner / group-restricted logic, evaluated in Python
    against one record. Branch order MUST match the filter's ``$or`` clauses.
    Used by GET single: a record the caller can't see returns 404 (not 403 —
    don't disclose existence). Also the gate for WRITE paths (update, upstream
    headers, delete, rate), which must not honor ``view_all``; read paths go
    through ``_user_can_read_record``.
    """
    if user_context.get("is_admin"):
        return True
    if record.visibility == "public":
        return True
    if record.visibility == "private":
        return is_owner(record, user_context, entity_type="custom_entity", action="read")
    if record.visibility == "group-restricted":
        user_groups = set(user_context.get("groups", []) or [])
        return bool(user_groups & set(record.allowed_groups))
    return False  # deny-by-default for any unknown visibility


def _require_owner_or_admin(
    record: CustomEntityRecord,
    user_context: dict,
) -> None:
    """Record-level analogue of ``_require_admin``.

    Raises HTTP 403 unless the caller owns the record or is an admin. Used on
    the MUTATING single-record paths (PUT/DELETE).
    """
    if is_owner_or_admin(record, user_context, entity_type="custom_entity", action="modify"):
        return
    raise HTTPException(status_code=403, detail="You do not have permission to modify this record")
