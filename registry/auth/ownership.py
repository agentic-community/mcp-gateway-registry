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
"""

import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from ..core.config import settings
from ..egress_auth.fallback_key import is_fallback_shaped
from ..egress_auth.service import vault_principal
from ..observability.meters import registry_records_created_without_owner_id_total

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
    if _record_field(record, "source") in EXTERNAL_SOURCES:
        return True
    return _record_field(record, "registered_by") in SYSTEM_OWNER_NAMES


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
