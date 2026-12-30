"""Record who owns a registry asset by the identity provider's account id.

A record's owner is the identity provider's immutable account id, stored as
``owner_id`` next to the existing owner name (``registered_by``, ``owner``,
``created_by`` or ``submitted_by``). The caller's id comes from
``vault_principal``, the function the egress vault keys on, so there is one
derivation of it. ``owner_provider`` names the login provider that issued the
id; it is for display and reports only and never decides anything.

This module writes and reads the fields. Creates take them from
``owner_fields_for_create``; ordinary updates pass through
``strip_owner_fields`` so they cannot change them. A caller with no usable id
(a static API key, a federation peer, an empty ``egress_user`` or a
``name:`` fallback key) creates records whose ``owner_id`` is None.

``OWNERSHIP_ID_MATCH_MODE`` says how records without an ``owner_id`` are to
be matched to their owners: ``legacy``, ``warn`` or ``strict``.
``current_id_match_mode`` reads it.

Every ownership decision goes through ``is_owner`` or ``is_owner_or_admin``
(``owner_fields_match`` and ``owner_matches`` when the caller has the fields
but not the record). A rating entry is matched to its rater the same way
by ``find_own_rating_index``. The rule:

- A record with an ``owner_id`` belongs to the caller whose account id equals
  it, in every mode. A caller with no account id never matches it, and
  neither does a caller who only has the same name.
- A record with no ``owner_id`` matches by its stored owner name in ``legacy``
  and ``warn``. ``warn`` also logs the match (at most once an hour per record,
  user and action in each process) and counts it. ``strict`` refuses it.
- A peer or catalog copy has no local owner.
- ``owner_provider`` is never compared, and a name match never writes an id.
- Anything malformed, or an unknown mode, refuses.
"""

import logging
import time
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from ..core.config import settings
from ..egress_auth.fallback_key import is_fallback_shaped
from ..egress_auth.service import vault_principal
from ..observability.meters import (
    registry_owner_check_total,
    registry_owner_name_match_total,
    registry_records_created_without_owner_id_total,
)

logger = logging.getLogger(__name__)

OWNER_ID_FIELD: str = "owner_id"
OWNER_PROVIDER_FIELD: str = "owner_provider"
OWNER_ID_ALIAS: str = "ownerId"
OWNER_PROVIDER_ALIAS: str = "ownerProvider"
SUBMITTER_OWNER_ID_FIELD: str = "submitter_owner_id"
SUBMITTER_OWNER_PROVIDER_FIELD: str = "submitter_owner_provider"

# The user context key that carries the display-only login provider.
LOGIN_PROVIDER_KEY: str = "login_provider"

# Every key an update payload may use to name an owner field. Agent cards
# serialize by alias, so the camelCase forms appear too.
OWNER_FIELD_KEYS: tuple[str, ...] = (
    OWNER_ID_FIELD,
    OWNER_ID_ALIAS,
    OWNER_PROVIDER_FIELD,
    OWNER_PROVIDER_ALIAS,
)

# The owner name fields, in the order a record is checked for one.
OWNER_NAME_FIELDS: tuple[str, ...] = (
    "registered_by",
    "owner",
    "created_by",
    "submitted_by",
)

# ``source`` values of records copied from an outside catalog.
EXTERNAL_SOURCES: frozenset[str] = frozenset({"anthropic", "agentcore", "asor"})

# Owner names the registry writes for itself, never a person.
SYSTEM_OWNER_NAMES: frozenset[str] = frozenset({"asor-federation"})

# Metric label for a create that names no entity type.
DEFAULT_ENTITY_TYPE_LABEL: str = "record"

# Values of the ``result`` label on registry_owner_check_total.
CHECK_RESULT_OWNER_ID: str = "owner_id"
CHECK_RESULT_OWNER_NAME: str = "owner_name"
CHECK_RESULT_ADMIN: str = "admin"
CHECK_RESULT_DENIED: str = "denied"

# Warn mode logs a name match at most once per window for each
# (entity type, path, username, action) key, in each process. The map of last
# log times is cleared when it reaches the cap, so it cannot grow without bound.
WARN_LOG_INTERVAL_SECONDS: int = 3600
WARN_LOG_MAX_KEYS: int = 10000

# Action label for a rating lookup; a rating has no owner id an admin can set.
RATING_ACTION: str = "rate"

_last_warned: dict[tuple[str, str, str, str], float] = {}


class IdMatchMode(StrEnum):
    """Values of OWNERSHIP_ID_MATCH_MODE.

    ``LEGACY`` matches records without an owner id by owner name, silently.
    ``WARN`` does the same, and logs and counts each match. ``STRICT`` leaves
    them to admins until an admin sets an owner id. A record with an owner id
    is compared by id in every mode.
    """

    LEGACY = "legacy"
    WARN = "warn"
    STRICT = "strict"


class OwnershipState(StrEnum):
    """How the registry knows who owns an asset."""

    VERIFIED = "verified"
    LEGACY = "legacy"
    FEDERATED = "federated"
    UNOWNED = "unowned"


def _record_field(
    record: Any,
    name: str,
) -> Any:
    """Read a field from a dict or a Pydantic model; None when absent."""
    if record is None:
        return None
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _usable_owner_id(
    value: object,
) -> str | None:
    """Return ``value`` when it can identify an owner, else None.

    A ``name:`` fallback key is derived from a login name, so it never counts
    as an account id.
    """
    if not isinstance(value, str) or not value:
        return None
    if is_fallback_shaped(value):
        return None
    return value


def _mode_for_name_match() -> IdMatchMode | None:
    """Return the configured mode, or None when the value is not a known mode.

    The Settings class rejects an unknown value at startup; this covers a
    value changed on the settings object afterwards. None refuses every name
    match (fail closed).
    """
    try:
        return current_id_match_mode()
    except ValueError:
        logger.error(
            "OWNERSHIP_ID_MATCH_MODE has an unknown value %r; refusing owner-name matches",
            settings.ownership_id_match_mode,
        )
        return None


def _count_check(
    entity_type: str,
    result: str,
) -> None:
    """Count one ownership decision on registry_owner_check_total."""
    registry_owner_check_total.labels(entity_type=entity_type, result=result).inc()


def _report_name_match(
    entity_type: str,
    path: str,
    username: str,
    action: str,
) -> None:
    """Count a warn-mode name match, and log it at most once a window per key.

    The metric carries only ``entity_type`` and ``action``. The path and the
    username go to the WARNING line, never to a metric label.
    """
    registry_owner_name_match_total.labels(entity_type=entity_type, action=action).inc()
    key = (entity_type, path, username, action)
    now = time.monotonic()
    last = _last_warned.get(key)
    if last is not None and now - last < WARN_LOG_INTERVAL_SECONDS:
        return
    if len(_last_warned) >= WARN_LOG_MAX_KEYS:
        _last_warned.clear()
    _last_warned[key] = now
    if action == RATING_ACTION:
        logger.warning(
            "Rating matched by name on an entry with no owner_id: entity_type=%s path=%s "
            "username=%s. OWNERSHIP_ID_MATCH_MODE=strict would add a new entry instead",
            entity_type,
            path,
            username,
        )
        return
    logger.warning(
        "Owner matched by name on a record with no owner_id: entity_type=%s path=%s "
        "username=%s action=%s. OWNERSHIP_ID_MATCH_MODE=strict would refuse this "
        "until an admin sets the record's owner id",
        entity_type,
        path,
        username,
        action,
    )


def _name_matches(
    stored_name: object,
    caller_name: object,
    *,
    entity_type: str,
    path: str,
    action: str,
) -> bool:
    """Apply the mode to a record that has no owner id.

    Returns True only in ``legacy`` or ``warn``, for a non-empty stored name
    that is not a registry system name and equals the caller's name exactly.
    ``warn`` reports the match.
    """
    mode = _mode_for_name_match()
    if mode is None or mode == IdMatchMode.STRICT:
        return False
    if not isinstance(stored_name, str) or not stored_name:
        return False
    if stored_name in SYSTEM_OWNER_NAMES:
        return False
    if not isinstance(caller_name, str) or stored_name != caller_name:
        return False
    if mode == IdMatchMode.WARN:
        _report_name_match(entity_type, path, caller_name, action)
    return True


def current_id_match_mode() -> IdMatchMode:
    """Return the configured OWNERSHIP_ID_MATCH_MODE.

    The setting is read on every call, so a test or an operator change to the
    settings object is seen at once. The Settings class already rejected any
    value outside the three modes at startup.

    Returns:
        The mode as an ``IdMatchMode``.

    Example:
        >>> current_id_match_mode()
        <IdMatchMode.WARN: 'warn'>
    """
    return IdMatchMode(settings.ownership_id_match_mode)


def is_external_record(
    record: Any,
) -> bool:
    """Return True for a peer copy, a catalog copy, or an ASOR agent.

    Such a record has no local owner, whatever its owner fields say.

    Args:
        record: A record dict or Pydantic model.

    Returns:
        True when the record came from a peer registry or an outside catalog.
    """
    if _record_field(record, "sync_metadata"):
        return True
    source = _record_field(record, "source")
    if isinstance(source, str) and source in EXTERNAL_SOURCES:
        return True
    registered_by = _record_field(record, "registered_by")
    return isinstance(registered_by, str) and registered_by in SYSTEM_OWNER_NAMES


def caller_owner_id(
    user_context: Mapping[str, Any] | None,
) -> str | None:
    """Return the caller's account id, or None when the caller has none.

    The id is ``vault_principal(user_context).user_id`` and nothing else, so
    ownership keys on exactly what the egress vault keys on.

    Args:
        user_context: The request's user context.

    Returns:
        The account id, or None for a caller with no per-user principal or a
        fallback-shaped key.

    Example:
        >>> caller_owner_id({"auth_method": "keycloak", "egress_user": "sub-1"})
        'sub-1'
    """
    if not user_context:
        return None
    principal = vault_principal(user_context)
    if principal is None:
        return None
    return _usable_owner_id(principal.user_id)


def caller_owner_provider(
    user_context: Mapping[str, Any] | None,
) -> str | None:
    """Return the login provider of the caller's id, for display only.

    Args:
        user_context: The request's user context.

    The value is the context's ``login_provider``: the provider the login
    stored on the session, or the auth server's ``provider`` claim on a bearer
    caller's registry token. ``provider`` is not read, because on a bearer path
    it holds the canonical auth method (``oauth2``) for every IdP.

    Returns:
        The login provider when the caller has an account id and the value is
        a non-empty string, else None. Never compared.
    """
    if not caller_owner_id(user_context):
        return None
    provider = (user_context or {}).get(LOGIN_PROVIDER_KEY)
    if isinstance(provider, str) and provider:
        return provider
    return None


def record_owner_id(
    record: Any,
) -> str | None:
    """Return the record's owner id, or None when nobody local has one.

    Args:
        record: A record dict or Pydantic model.

    Returns:
        The stored ``owner_id`` when it is usable and the record is local.
    """
    if is_external_record(record):
        return None
    return _usable_owner_id(_record_field(record, OWNER_ID_FIELD))


def legacy_owner_name(
    record: Any,
) -> str | None:
    """Return the stored owner name of a record.

    Args:
        record: A record dict or Pydantic model.

    Returns:
        The first non-empty name in ``OWNER_NAME_FIELDS``, or None.
    """
    for field in OWNER_NAME_FIELDS:
        value = _record_field(record, field)
        if isinstance(value, str) and value:
            return value
    return None


def ownership_state(
    record: Any,
) -> OwnershipState:
    """Classify how the registry knows who owns a record.

    Args:
        record: A record dict or Pydantic model.

    Returns:
        ``FEDERATED`` for external records, ``VERIFIED`` when a usable
        ``owner_id`` is stored, ``LEGACY`` when only a name is stored, and
        ``UNOWNED`` otherwise.
    """
    if is_external_record(record):
        return OwnershipState.FEDERATED
    if record_owner_id(record):
        return OwnershipState.VERIFIED
    if legacy_owner_name(record):
        return OwnershipState.LEGACY
    return OwnershipState.UNOWNED


def owner_fields_for_create(
    user_context: Mapping[str, Any] | None,
    entity_type: str = "",
    path: str = "",
) -> dict[str, str | None]:
    """Return the owner fields for a new record, taken from the caller.

    A caller with no account id still creates the record; its ``owner_id``
    is None, one INFO line says so, and
    ``registry_records_created_without_owner_id_total`` counts it.

    Args:
        user_context: The creating request's user context, or None for a
            caller that has none (internal service registration).
        entity_type: Asset type, for the log line and the metric label.
        path: Asset path or name, for the log line only.

    Returns:
        ``{"owner_id": ..., "owner_provider": ...}``.

    Example:
        >>> owner_fields_for_create(
        ...     {"auth_method": "oauth2", "egress_user": "sub-1", "login_provider": "keycloak"}
        ... )
        {'owner_id': 'sub-1', 'owner_provider': 'keycloak'}
    """
    owner_id = caller_owner_id(user_context)
    if owner_id is None:
        entity_label = entity_type or DEFAULT_ENTITY_TYPE_LABEL
        auth_method = (user_context or {}).get("auth_method")
        logger.info(
            "Registering %s %s with no owner account id (auth_method=%s)",
            entity_label,
            path,
            auth_method,
        )
        registry_records_created_without_owner_id_total.labels(
            entity_type=entity_label,
        ).inc()
    return {
        OWNER_ID_FIELD: owner_id,
        OWNER_PROVIDER_FIELD: caller_owner_provider(user_context),
    }


def submitter_fields_for_create(
    user_context: Mapping[str, Any] | None,
    entity_type: str = "agent_batch_job",
    path: str = "",
) -> dict[str, str | None]:
    """Return the submitter owner fields for a new batch job.

    Args:
        user_context: The submitting request's user context.
        entity_type: Asset type, for the log line and the metric label.
        path: Job id, for the log line only.

    Returns:
        ``{"submitter_owner_id": ..., "submitter_owner_provider": ...}``.
    """
    fields = owner_fields_for_create(user_context, entity_type=entity_type, path=path)
    return {
        SUBMITTER_OWNER_ID_FIELD: fields[OWNER_ID_FIELD],
        SUBMITTER_OWNER_PROVIDER_FIELD: fields[OWNER_PROVIDER_FIELD],
    }


def strip_owner_fields(
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Remove owner fields from an update payload, in place, and return it.

    Every ordinary update passes through this, so no edit, overwrite or
    rebuild can set or change who owns a record.

    Args:
        updates: The update payload.

    Returns:
        The same dict, without ``owner_id``, ``owner_provider`` or their
        camelCase aliases.
    """
    for key in OWNER_FIELD_KEYS:
        if key in updates:
            updates.pop(key)
            logger.debug("Dropped %s from an update payload", key)
    return updates


def clear_owner_fields(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Set a copied record's owner fields to None, in place, and return it.

    For records imported from a peer registry: whatever owner id the peer sent
    belongs to the peer's users, never to an account here.

    Args:
        record: The imported record dict.

    Returns:
        The same dict, with ``owner_id`` and ``owner_provider`` set to None and
        their camelCase aliases removed.
    """
    strip_owner_fields(record)
    record[OWNER_ID_FIELD] = None
    record[OWNER_PROVIDER_FIELD] = None
    return record


def name_match_allowed() -> bool:
    """Return True when records with no owner id may still match by owner name.

    True in ``legacy`` and ``warn``; False in ``strict`` and for an unknown
    mode. For a database filter that has to decide before it sees a record;
    everything that holds the record uses ``is_owner`` instead.

    Returns:
        Whether a legacy owner-name clause belongs in the filter.
    """
    mode = _mode_for_name_match()
    return mode is not None and mode != IdMatchMode.STRICT


def owner_query_clauses(
    name_field: str,
    user_context: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return database filter clauses that select the records the caller owns.

    The same rule as ``is_owner``, for a list query that filters in the
    database: one clause for the caller's account id, and, outside
    ``strict``, one for the caller's name on records with no ``owner_id``
    (``{"owner_id": None}`` matches a missing field or a null in MongoDB and
    DocumentDB, so a record with an id never matches by name). Combine the
    clauses with ``$or``. A caller with neither gets no clauses.

    The database cannot log, so a caller that applies the name clause reports
    the records it returns with ``is_owner``.

    Args:
        name_field: The record's owner name field (``owner``, ``registered_by``).
        user_context: The caller's user context.

    Returns:
        Zero, one or two filter dicts.
    """
    clauses: list[dict[str, Any]] = []
    caller_id = caller_owner_id(user_context)
    if caller_id:
        clauses.append({OWNER_ID_FIELD: caller_id})
    username = (user_context or {}).get("username")
    if not isinstance(username, str) or not username or username in SYSTEM_OWNER_NAMES:
        return clauses
    if name_match_allowed():
        clauses.append({OWNER_ID_FIELD: None, name_field: username})
    return clauses


def owner_matches(
    stored_id: object,
    stored_name: object,
    caller_id: object,
    caller_name: object,
    *,
    entity_type: str,
    path: str,
    action: str,
) -> bool:
    """Decide ownership from bare values. The whole rule lives here.

    A stored id, when present, decides alone: the caller owns the record only
    when its usable account id equals it, whatever the mode and whatever the
    names. A stored value that is present but not a usable id (empty, not a
    string, or a ``name:`` fallback key) refuses. With no stored id, the
    stored name decides in ``legacy`` and ``warn`` and nothing matches in
    ``strict``. Nothing is written either way.

    The batch worker, which has no user context, calls this with the job's
    submitter fields. Everything else goes through ``owner_fields_match``,
    ``is_owner`` or ``is_owner_or_admin``.

    Args:
        stored_id: The record's ``owner_id`` (or a job's
            ``submitter_owner_id``), None when it has none.
        stored_name: The record's owner name.
        caller_id: The caller's account id, None when it has none.
        caller_name: The caller's username.
        entity_type: Asset type, for the metrics and the warn log.
        path: Asset path or id, for the warn log only.
        action: Short verb (read, modify, delete, toggle, bind), for the
            metrics and the warn log.

    Returns:
        True when the caller owns the record.

    Example:
        >>> owner_matches("sub-1", "dana", "sub-2", "dana",
        ...               entity_type="server", path="/s", action="modify")
        False
    """
    if stored_id is not None:
        usable_stored_id = _usable_owner_id(stored_id)
        matched = usable_stored_id is not None and usable_stored_id == _usable_owner_id(caller_id)
        _count_check(entity_type, CHECK_RESULT_OWNER_ID if matched else CHECK_RESULT_DENIED)
        return matched
    matched = _name_matches(
        stored_name,
        caller_name,
        entity_type=entity_type,
        path=path,
        action=action,
    )
    _count_check(entity_type, CHECK_RESULT_OWNER_NAME if matched else CHECK_RESULT_DENIED)
    return matched


def owner_fields_match(
    owner_id: object,
    owner_name: object,
    user_context: Mapping[str, Any] | None,
    *,
    entity_type: str,
    path: str,
    action: str,
) -> bool:
    """Decide ownership from a record's owner fields and the caller's context.

    For callers that hold the fields but not the record (a search hit, a
    listing row). The caller's id comes from ``caller_owner_id`` and its name
    from the context's ``username``.

    Args:
        owner_id: The record's ``owner_id``, None when it has none.
        owner_name: The record's owner name.
        user_context: The request's user context.
        entity_type: Asset type, for the metrics and the warn log.
        path: Asset path, for the warn log only.
        action: Short verb, for the metrics and the warn log.

    Returns:
        True when the caller owns the record. Admins are not special here.
    """
    return owner_matches(
        owner_id,
        owner_name,
        caller_owner_id(user_context),
        (user_context or {}).get("username"),
        entity_type=entity_type,
        path=path,
        action=action,
    )


def is_owner(
    record: Any,
    user_context: Mapping[str, Any] | None,
    *,
    entity_type: str,
    action: str,
) -> bool:
    """Return True when the caller owns the record. Admins are not special here.

    A peer or catalog copy is never owned. Otherwise the record's
    ``owner_id`` and owner name go to ``owner_matches``.

    Args:
        record: A record dict or Pydantic model.
        user_context: The request's user context.
        entity_type: Asset type, for the metrics and the warn log.
        action: Short verb (read, modify, delete, toggle, bind).

    Returns:
        True when the caller owns the record.
    """
    if is_external_record(record):
        _count_check(entity_type, CHECK_RESULT_DENIED)
        return False
    return owner_fields_match(
        _record_field(record, OWNER_ID_FIELD),
        legacy_owner_name(record),
        user_context,
        entity_type=entity_type,
        path=str(_record_field(record, "path") or ""),
        action=action,
    )


def find_own_rating_index(
    rating_details: list[dict[str, Any]],
    caller_id: object,
    caller_name: object,
    *,
    entity_type: str,
    path: str,
) -> int | None:
    """Return the position of the caller's own entry in a rating list.

    The rating form of ``owner_matches``. An entry that carries an
    ``owner_id`` belongs only to the caller whose account id equals it, in
    every mode. An entry without one (a rating saved before account ids were
    recorded) belongs to the caller whose username equals its ``user`` in
    ``legacy`` and ``warn``, and to nobody in ``strict``. ``warn`` logs and
    counts that name match with the action ``rate``. Entries found by id are
    preferred, so a caller with both kinds of entry updates the id one.
    Nothing is written here, and a name match never adds an id to an entry.

    Args:
        rating_details: The record's rating entries.
        caller_id: The rater's account id, None when it has none.
        caller_name: The rater's username.
        entity_type: Asset type, for the metrics and the warn log.
        path: Asset path, for the warn log only.

    Returns:
        The index of the caller's entry, or None when the caller has none.

    Example:
        >>> find_own_rating_index([{"user": "dana", "owner_id": "sub-1", "rating": 4}],
        ...                       "sub-2", "dana", entity_type="server", path="/s")
    """
    usable_caller_id = _usable_owner_id(caller_id)
    if usable_caller_id is not None:
        for index, entry in enumerate(rating_details):
            if _usable_owner_id(_record_field(entry, OWNER_ID_FIELD)) == usable_caller_id:
                _count_check(entity_type, CHECK_RESULT_OWNER_ID)
                return index
    for index, entry in enumerate(rating_details):
        if _record_field(entry, OWNER_ID_FIELD) is not None:
            continue
        if _name_matches(
            _record_field(entry, "user"),
            caller_name,
            entity_type=entity_type,
            path=path,
            action=RATING_ACTION,
        ):
            _count_check(entity_type, CHECK_RESULT_OWNER_NAME)
            return index
    _count_check(entity_type, CHECK_RESULT_DENIED)
    return None


def is_owner_or_admin(
    record: Any,
    user_context: Mapping[str, Any] | None,
    *,
    entity_type: str,
    action: str,
) -> bool:
    """Return True for an admin, or for the record's owner.

    The read-only admin grant (``view_all``) never counts here: this decides
    writes and owner-only reads.

    Args:
        record: A record dict or Pydantic model.
        user_context: The request's user context.
        entity_type: Asset type, for the metrics and the warn log.
        action: Short verb (read, modify, delete, toggle, bind).

    Returns:
        True for an admin or the owner.
    """
    if user_context and user_context.get("is_admin"):
        _count_check(entity_type, CHECK_RESULT_ADMIN)
        return True
    return is_owner(record, user_context, entity_type=entity_type, action=action)
