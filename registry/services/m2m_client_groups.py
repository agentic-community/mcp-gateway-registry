"""Group assignment for IdP machine-to-machine clients.

A machine client's groups are what the gateway turns into scopes, so this is an
authorization surface, and it is shared by every IdP integration that syncs M2M
clients (Okta, Auth0 today).

Two things live here:

1. The env-var mapping parser. It is fail-closed by design: a client_id that is
   not explicitly listed is synced with NO groups. That is what stops an attacker
   who can influence the IdP's API response, point the domain at a rogue tenant,
   or write to MongoDB from having an injected client_id auto-granted privileged
   RBAC.

2. The group write. Every M2M client is recorded twice -- in its provider-specific
   collection and in the generic ``idp_m2m_clients`` collection -- and the
   auth-server's M2M group enrichment reads the GENERIC one. Writing only the
   provider collection would leave a client's effective groups unchanged at
   validate time while the admin UI showed the new ones.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


def load_client_groups_mapping(env_var: str) -> dict[str, list[str]]:
    """Load a client-id -> groups mapping from ``env_var``.

    Args:
        env_var: Name of the environment variable holding a JSON object of
            client_id -> [group names] (e.g. ``OKTA_M2M_CLIENT_GROUPS``).

    Returns:
        The mapping. Empty when the variable is unset, not valid JSON, or not a
        JSON object -- no client is auto-assigned any group in those cases.
        Individual entries whose value is not a list of strings are dropped with a
        warning; the remaining well-formed entries are still honored.
    """
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        logger.error(
            "%s is not valid JSON; no M2M client groups will be assigned: %s",
            env_var,
            exc,
        )
        return {}

    if not isinstance(parsed, dict):
        logger.error(
            "%s must be a JSON object of client_id -> [groups]; got %s. "
            "No M2M client groups will be assigned.",
            env_var,
            type(parsed).__name__,
        )
        return {}

    mapping: dict[str, list[str]] = {}
    for client_id, groups in parsed.items():
        if (
            isinstance(client_id, str)
            and isinstance(groups, list)
            and all(isinstance(g, str) for g in groups)
        ):
            mapping[client_id] = groups
        else:
            logger.warning(
                "Ignoring malformed %s entry for client_id=%r (expected list[str])",
                env_var,
                client_id,
            )
    return mapping


async def read_client_groups(collection: Any, client_id: str) -> list[str]:
    """Return the groups recorded for ``client_id``, or [] when it is unknown."""
    doc = await collection.find_one({"client_id": client_id})
    if doc:
        return doc.get("groups", [])
    return []


async def write_client_groups(
    provider_collection: Any,
    idp_collection: Any,
    client_id: str,
    groups: list[str],
) -> bool:
    """Record a client's groups in both the provider and the generic collection.

    The generic ``idp_m2m_clients`` collection is the one the auth-server reads
    when it enriches an M2M token's groups, so both writes must happen or the
    change does not take effect where it matters.

    Args:
        provider_collection: The IdP-specific collection.
        idp_collection: The generic ``idp_m2m_clients`` collection.
        client_id: Client whose groups are being set.
        groups: The new group list (replaces, not merges).

    Returns:
        True when the provider record was updated, False when no such client
        exists.
    """
    updated_at = datetime.now(UTC)

    result = await provider_collection.update_one(
        {"client_id": client_id},
        {"$set": {"groups": groups, "updated_at": updated_at}},
    )
    await idp_collection.update_one(
        {"client_id": client_id},
        {"$set": {"groups": groups, "updated_at": updated_at}},
    )

    if result.modified_count > 0:
        logger.info(f"Updated groups for client {client_id}: {groups}")
        return True

    logger.warning(f"Client {client_id} not found for update")
    return False
