"""Server-side OAuth session store, shared by the auth server and the registry.

The browser cookie holds only an opaque, signed `session_id`. The full session
record (username, groups, optional id_token) lives in MongoDB/DocumentDB so it
cannot blow the 4 KB browser cookie limit when an external IdP returns a large
groups claim.

Process roles:
    - The auth server is the writer: `create_session` on OAuth callback, and it
      is the only path that ensures the collection's indexes exist.
    - The registry is a reader/deleter: `resolve_session` on every authenticated
      request, `delete_session` on logout.
    Both processes share this one implementation so the stored field list, the
    expiry semantics and the hydrated result keys cannot drift apart.

Sensitivity model:
    - Username, email, name, groups, provider, auth_method are stored as-is.
      They were already client-visible in the previous signed-cookie payload.
    - `id_token` is the only true bearer credential and is encrypted with
      AES-GCM using a key derived from `SECRET_KEY` via HKDF. Rotating
      `SECRET_KEY` invalidates stored id_tokens — the same blast radius as
      cookie rotation today.

Failure semantics:
    - `resolve_session` returns None on any read failure (network blip, replica
      lag, missing document). Callers must treat None as 401. We never raise
      500 from a transient store failure; the client retries.
    - `delete_session` returns False on any failure; logout proceeds to clear
      the cookie regardless.
"""

import logging
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection
from pymongo import ASCENDING, ReadPreference, WriteConcern

from common.auth.session_crypto import decrypt_id_token, encrypt_id_token
from common.observability.meters import session_store_resolve_total
from common.storage.client import get_collection_name, get_documentdb_client

logger = logging.getLogger(__name__)

COLLECTION_BASE_NAME: str = "oauth_sessions"
SESSION_ID_BYTES: int = 32

_collection: AsyncIOMotorCollection | None = None
_indexes_created: bool = False

# `session_store_resolve_total` labels, emitted from resolve_session in both
# processes:
#   hit          - record found, valid, returned
#   miss         - empty session_id or no document found
#   expired      - document exists but expires_at <= now
#   store_error  - read raised (network blip, replica lag, etc.)


async def _create_indexes(collection: AsyncIOMotorCollection) -> None:
    """Create the session collection's indexes once per process, best-effort.

    Writer-side only: a reader process must not create indexes as a side
    effect of resolving a session.
    """
    global _indexes_created

    try:
        await collection.create_index(
            [("session_id", ASCENDING)],
            unique=True,
            name="ux_session_id",
        )
        # TTL on a single date field. expireAfterSeconds=0 means "expire
        # documents at the time stored in the field" — supported by both
        # MongoDB and DocumentDB.
        await collection.create_index(
            [("expires_at", ASCENDING)],
            expireAfterSeconds=0,
            name="ttl_expires_at",
        )
        _indexes_created = True
        logger.info(f"Created indexes for {collection.name} collection")
    except Exception as e:
        logger.warning(f"Could not create indexes for {collection.name}: {e}")


async def _get_collection(*, ensure_indexes: bool = False) -> AsyncIOMotorCollection:
    """Get the oauth_sessions collection.

    Configures w:majority writes and primaryPreferred reads to mitigate the
    multi-replica read-after-write window: the cookie is set on the client
    after the write returns, so subsequent reads must see the document. Both
    are no-ops on a standalone single-node MongoDB but are required on
    multi-node clusters.

    Uses the shared namespaced collection naming (`<base>_<namespace>`) so this
    collection follows the same convention as the rest of the MongoDB
    collections (multi-tenant deployments rely on this).

    Args:
        ensure_indexes: When True, lazily create the unique/TTL indexes on
            first use. Only the session-creating (writer) path passes True.
    """
    global _collection

    collection = _collection
    if collection is None:
        db = await get_documentdb_client()
        collection = db.get_collection(
            get_collection_name(COLLECTION_BASE_NAME),
            write_concern=WriteConcern(w="majority"),
            read_preference=ReadPreference.PRIMARY_PREFERRED,
        )
        _collection = collection

    if ensure_indexes and not _indexes_created:
        await _create_indexes(collection)

    return collection


def generate_session_id() -> str:
    """Generate a fresh opaque session identifier."""
    return secrets.token_hex(SESSION_ID_BYTES)


async def create_session(
    username: str,
    email: str | None,
    name: str | None,
    groups: list[str],
    provider: str,
    auth_method: str,
    max_age_seconds: int,
    egress_user: str,
    id_token: str | None = None,
    subject: str | None = None,
    entra_graph_groups_resolved: bool = False,
) -> str:
    """Persist a new session and return its opaque session_id.

    Args:
        username: Authenticated user identity (display / login id).
        email: Optional user email.
        name: Optional user display name.
        groups: External IdP groups (may be empty).
        provider: OAuth provider key (e.g. "keycloak", "entra").
        auth_method: Always "oauth2" today.
        max_age_seconds: Session lifetime — drives the TTL document field.
        egress_user: The session's per-user egress vault key, computed once at
            login: the account id, or for a provider allowed to log in without
            one, the namespaced username fallback key. Every reader of the
            session's key reads this field through
            ``common.egress_auth.session_vault_user.session_vault_user_id``,
            so the auth server and the registry cannot key one session apart.
            ``""`` when the login owns no vault bucket.
        id_token: Optional OIDC id_token, encrypted at rest. Required for
            SSO logout via id_token_hint; only pass None when the IdP did
            not return one.
        subject: The account id (an OIDC ``sub``, or the provider's
            ``subject_claim``). Persisted for the audit identity and for a
            registry from an earlier release, which keys the vault on it; this
            release keys on ``egress_user``.
        entra_graph_groups_resolved: Whether Entra Graph confirmed membership at
            login, including an empty result. Prevents local fallback from
            replacing the verified result on later session-cookie requests.

    Returns:
        Opaque session_id to be embedded in the signed session cookie.
    """
    session_id = generate_session_id()
    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=max_age_seconds)

    document: dict[str, Any] = {
        "session_id": session_id,
        "username": username,
        "email": email,
        "name": name,
        "groups": groups,
        "provider": provider,
        "auth_method": auth_method,
        "egress_user": egress_user,
        "created_at": now,
        "expires_at": expires_at,
    }
    if entra_graph_groups_resolved:
        document["entra_graph_groups_resolved"] = True
    if subject:
        document["subject"] = subject
    if id_token:
        document["id_token_encrypted"] = encrypt_id_token(id_token)

    collection = await _get_collection(ensure_indexes=True)
    await collection.insert_one(document)
    logger.debug(f"Created session for user {username} (provider={provider})")
    return session_id


async def resolve_session(session_id: str) -> dict[str, Any] | None:
    """Look up a session by id, hydrating id_token if encrypted.

    Returns None on any failure (missing, expired, store unavailable). Callers
    must translate None into 401 and never propagate exceptions.
    """
    if not session_id:
        session_store_resolve_total.labels(result="miss").inc()
        return None

    try:
        collection = await _get_collection()
        doc = await collection.find_one({"session_id": session_id})
    except Exception as e:
        logger.warning(f"Session store read failed: {e}")
        session_store_resolve_total.labels(result="store_error").inc()
        return None

    if not doc:
        session_store_resolve_total.labels(result="miss").inc()
        return None

    expires_at = doc.get("expires_at")
    if expires_at is not None:
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= datetime.now(UTC):
            session_store_resolve_total.labels(result="expired").inc()
            return None

    result: dict[str, Any] = {
        "session_id": doc["session_id"],
        "username": doc.get("username"),
        "email": doc.get("email"),
        "name": doc.get("name"),
        "groups": doc.get("groups", []),
        "provider": doc.get("provider"),
        "auth_method": doc.get("auth_method"),
        # The vault key computed at login. Read only through
        # session_vault_user_id; a session stored before the field existed
        # projects None here and owns no vault key.
        "egress_user": doc.get("egress_user"),
        # OIDC sub, when the callback persisted it.
        "subject": doc.get("subject"),
        "entra_graph_groups_resolved": doc.get("entra_graph_groups_resolved") is True,
    }

    encrypted = doc.get("id_token_encrypted")
    if encrypted:
        try:
            result["id_token"] = decrypt_id_token(encrypted)
        except Exception as e:
            logger.warning(f"Failed to decrypt id_token for session: {e}")

    session_store_resolve_total.labels(result="hit").inc()
    return result


async def delete_session(session_id: str) -> bool:
    """Delete a session record. Returns True if the document existed.

    Logout calls this before clearing the cookie so a stolen cookie cannot be
    replayed against the still-valid server record.
    """
    if not session_id:
        return False
    try:
        collection = await _get_collection()
        result = await collection.delete_one({"session_id": session_id})
        return result.deleted_count > 0
    except Exception as e:
        logger.warning(f"Session store delete failed: {e}")
        return False
