from __future__ import annotations

import logging
import os
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from ..audit.context import set_audit_action
from ..auth.csrf import verify_csrf_token_flexible
from ..auth.dependencies import nginx_proxied_auth
from ..core.metrics import M2M_ORPHAN_CLEANUPS_TOTAL
from ..repositories.documentdb.client import get_documentdb_client
from ..schemas.management import (
    GroupCreateRequest,
    GroupDeleteResponse,
    GroupDetailResponse,
    GroupListResponse,
    GroupSummary,
    GroupUpdateRequest,
    HumanUserRequest,
    M2MAccountRequest,
    UpdateUserGroupsRequest,
    UpdateUserGroupsResponse,
    UserDeleteResponse,
    UserListResponse,
    UserSummary,
)
from ..schemas.ownership_models import OwnedAsset
from ..services import admin_safety, ownership_service, scope_service
from ..services.admin_safety import AdminSafetyError
from ..utils.iam_errors import IdPForbiddenError, IdPNotFoundError
from ..utils.iam_manager import get_iam_manager
from ._admin_grant_audit import audit_admin_grant

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/management", tags=["Management API"])

AUTH_PROVIDER: str = os.environ.get("AUTH_PROVIDER", "keycloak")

# The collection the auth server reads groups from when a token has none.
USER_GROUPS_COLLECTION: str = "idp_user_groups"

# Audit idp_skip_reason values for a delete that did not reach the IdP.
IDP_SKIP_NOT_FOUND: str = "not_found"
IDP_SKIP_NOT_IMPLEMENTED: str = "not_implemented"


def _translate_iam_error(exc: Exception) -> HTTPException:
    """
    Map IAM admin errors to HTTP responses.

    Works for both Keycloak and Entra ID error messages.

    Args:
        exc: The exception from IAM operations

    Returns:
        HTTPException with appropriate status code
    """
    # Classify on the raw message but do NOT reflect it back: IdP (Keycloak/Entra)
    # error strings can carry internal URLs, config, and stack context. Return a
    # generic, category-appropriate message instead of the raw exception text.
    if isinstance(exc, NotImplementedError):
        # A read-only provider (Cognito writes, generic OIDC) refused the
        # operation before contacting the IdP; nothing was changed.
        return HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Not supported by the configured identity provider",
        )

    lowered = str(exc).lower()
    status_code = status.HTTP_502_BAD_GATEWAY
    detail = "IAM provider error"

    if any(keyword in lowered for keyword in ("already exists", "not found", "provided")):
        status_code = status.HTTP_400_BAD_REQUEST
        detail = "Invalid IAM request (see server logs for details)"

    return HTTPException(status_code=status_code, detail=detail)


def _normalize_agent_path(path: str) -> str:
    """
    Normalize agent path to ensure it has a leading slash.

    Args:
        path: Agent path to normalize

    Returns:
        Normalized path with leading slash
    """
    if not path:
        return path
    path = path.strip()
    if not path.startswith("/"):
        path = "/" + path
    if path.endswith("/") and len(path) > 1:
        path = path.rstrip("/")
    return path


# Spellings of the "all agents" wildcard that clients may submit. They all
# coerce to the canonical "all" before storage so the resolver / filter at
# registry/api/agent_routes.py and registry/services/visibility.py (both of
# which only check for the literal "all") work uniformly. Without this
# coercion, "*" passed through `_normalize_agent_path` becomes "/*" - a
# literal path no agent has, so the group grants access to nothing.
_AGENT_WILDCARDS: frozenset[str] = frozenset({"all", "*", "/*"})


def _coerce_agent_wildcard(value: str) -> str | None:
    """Return canonical "all" if value is a known agent wildcard, else None."""
    if isinstance(value, str) and value.strip() in _AGENT_WILDCARDS:
        return "all"
    return None


def _normalize_agent_entries(values: list) -> list:
    """Normalize a list of agent identifiers. Wildcards collapse to "all",
    literal paths get a leading slash via `_normalize_agent_path`. Duplicate
    canonical values are dropped so ["*", "all"] becomes ["all"]."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        if not raw:
            continue
        canonical = _coerce_agent_wildcard(raw) or _normalize_agent_path(raw)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def _normalize_agent_paths_in_scope_config(
    agent_access: list | None,
    ui_permissions: dict | None,
) -> tuple[list | None, dict | None]:
    """
    Normalize agent paths in agent_access and ui_permissions.

    Per-agent grants name the agent's path. This stores them with a leading
    slash, and collapses every spelling of the "all agents" wildcard to the
    canonical "all" string the downstream filter and visibility checks look
    for. The permission check accepts a path in either slash form
    (``grant_list_allows`` in registry/auth/asset_permissions.py), so the
    stored form is for consistency, not for matching.

    Args:
        agent_access: List of agent paths
        ui_permissions: Dict of UI permissions

    Returns:
        Tuple of (normalized_agent_access, normalized_ui_permissions)
    """
    # Normalize agent_access
    if agent_access:
        agent_access = _normalize_agent_entries(agent_access)

    # Normalize agent-related ui_permissions
    if ui_permissions:
        for key in [
            "list_agents",
            "get_agent",
            "publish_agent",
            "modify_agent",
            "delete_agent",
            "toggle_agent",
        ]:
            if key in ui_permissions and isinstance(ui_permissions[key], list):
                ui_permissions[key] = _normalize_agent_entries(ui_permissions[key])

    return agent_access, ui_permissions


def _scope_config_for_create(
    payload: GroupCreateRequest,
) -> tuple[list, dict, list]:
    """Return the normalized (server_access, ui_permissions, agent_access) to create.

    ScopeConfig fields default to None (so PATCH can tell omitted from
    provided); for a create, None means empty.
    """
    server_access: list = []
    ui_permissions: dict = {}
    agent_access: list = []
    if payload.scope_config is not None:
        if payload.scope_config.server_access is not None:
            server_access = [
                rule.model_dump(exclude_unset=True) for rule in payload.scope_config.server_access
            ]
        if payload.scope_config.ui_permissions is not None:
            ui_permissions = payload.scope_config.ui_permissions
        if payload.scope_config.agent_access is not None:
            agent_access = payload.scope_config.agent_access

    # Normalize agent paths to ensure they have leading slashes
    agent_access, ui_permissions = _normalize_agent_paths_in_scope_config(
        agent_access, ui_permissions
    )
    return server_access, ui_permissions or {}, agent_access or []


def _scope_config_for_update(
    payload: GroupUpdateRequest,
    existing_group: dict,
    group_name: str,
) -> tuple[list, dict, list, list]:
    """Return the (server_access, ui_permissions, group_mappings, agent_access) to store.

    ScopeConfig fields default to None, so an omitted field means "preserve
    the stored value" while a provided field replaces it. import_group
    rewrites the whole document, so every omitted field must be carried
    forward here or it is wiped (critical for group_mappings, which holds
    Entra Object IDs, and for the grants in ui_permissions).
    """
    server_access = None
    ui_permissions = None
    group_mappings = None
    agent_access = None
    if payload.scope_config is not None:
        if payload.scope_config.server_access is not None:
            server_access = [
                rule.model_dump(exclude_unset=True) for rule in payload.scope_config.server_access
            ]
        ui_permissions = payload.scope_config.ui_permissions
        group_mappings = payload.scope_config.group_mappings
        agent_access = payload.scope_config.agent_access

    if group_mappings is None:
        group_mappings = existing_group.get("group_mappings", [group_name])
    if agent_access is None:
        agent_access = existing_group.get("agent_access", [])
    if ui_permissions is None:
        ui_permissions = existing_group.get("ui_permissions", {})
    if server_access is None:
        server_access = existing_group.get("server_access", [])

    # Normalize agent paths to ensure they have leading slashes
    agent_access, ui_permissions = _normalize_agent_paths_in_scope_config(
        agent_access, ui_permissions
    )
    return server_access, ui_permissions, group_mappings, agent_access


def _require_admin(user_context: dict) -> None:
    """
    Verify user has admin permissions.

    Args:
        user_context: User context from authentication

    Raises:
        HTTPException: If user is not an admin
    """
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permissions are required for this operation",
        )


def _admin_safety_http(exc: AdminSafetyError) -> HTTPException:
    """Translate an AdminSafetyError into an HTTPException.

    Fail-closed guard failures surface as 4xx/5xx with the guard's own detail so
    the operator sees exactly why the intra-admin safety check refused.
    """
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


async def _delete_from_idp(
    username: str,
) -> tuple[bool, str | None]:
    """Delete the user from the identity provider.

    Returns:
        ``(deleted, skip_reason)``. A user the IdP does not know (it may exist
        only in the registry's MongoDB collections) is ``(False, "not_found")``.
        PingFederate, whose IAM manager cannot delete users, is
        ``(False, "not_implemented")``, so the registry-side cleanups still run.

    Raises:
        HTTPException: Any other IdP failure.
    """
    iam = get_iam_manager()
    try:
        await iam.delete_user(username=username)
    except NotImplementedError:
        logger.info(f"IdP cannot delete users; cleaning up registry records for '{username}' only")
        return False, IDP_SKIP_NOT_IMPLEMENTED
    except Exception as exc:
        if "not found" not in str(exc).lower():
            raise _translate_iam_error(exc) from exc
        return False, IDP_SKIP_NOT_FOUND
    return True, None


def _username_pattern(
    username: str,
) -> re.Pattern:
    """Case-insensitive exact match, for the M2M and user-group cleanups."""
    return re.compile(f"^{re.escape(username)}$", re.IGNORECASE)


async def _remove_m2m_client(
    username: str,
    idp_deleted: bool,
) -> bool:
    """Remove the user's idp_m2m_clients record, if any.

    Handles orphaned records that exist in MongoDB but not in the IdP. The
    case-insensitive match keeps parity with the list handler's dedup.
    """
    try:
        db = await get_documentdb_client()
        username_ci = _username_pattern(username)
        result = await db["idp_m2m_clients"].delete_one(
            {"$or": [{"client_id": username_ci}, {"name": username_ci}]}
        )
    except Exception as e:
        logger.warning(
            f"Failed to remove M2M client '{username}' from MongoDB "
            f"(idp_deleted={idp_deleted}): {e}"
        )
        return False
    if result.deleted_count > 0:
        logger.info(f"Removed M2M client '{username}' from MongoDB idp_m2m_clients")
        return True
    return False


async def _remove_user_group_row(
    username: str,
) -> bool:
    """Remove the user's idp_user_groups row, so a later account with the name
    does not inherit its groups.

    Returns:
        True when a row was removed.
    """
    try:
        db = await get_documentdb_client()
        result = await db[USER_GROUPS_COLLECTION].delete_one(
            {"username": _username_pattern(username)}
        )
    except Exception as e:
        logger.warning(f"Failed to remove the idp_user_groups row of '{username}': {e}")
        return False
    if result.deleted_count > 0:
        logger.info(f"Removed the idp_user_groups row of '{username}'")
        return True
    return False


async def _owned_assets_or_empty(
    username: str,
) -> list[OwnedAsset]:
    """List the user's records; a failed read is logged and never blocks the delete."""
    try:
        return await ownership_service.assets_owned_by_name(username)
    except Exception as e:
        logger.error(f"Could not list the records owned by '{username}': {e}")
        return []


@router.get("/iam/users", response_model=UserListResponse)
async def management_list_users(
    search: str | None = None,
    limit: int = 500,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """List users from the configured identity provider (admin only)."""
    _require_admin(user_context)

    iam = get_iam_manager()

    try:
        raw_users = await iam.list_users(search=search, max_results=limit)
        logger.debug(f"[LIST_USERS] Retrieved {len(raw_users)} users from IAM")
    except Exception as exc:
        logger.error(f"[LIST_USERS] Exception calling list_users: {type(exc).__name__}: {exc}")
        raise _translate_iam_error(exc) from exc

    # Include M2M clients from MongoDB for all providers
    try:
        db = await get_documentdb_client()
        collection = db["idp_m2m_clients"]

        # Query M2M clients from MongoDB
        cursor = collection.find({})
        m2m_docs = await cursor.to_list(length=None)

        # Deduplicate: skip MongoDB entries whose client_id already appears
        # in the IdP results (e.g. Keycloak already lists M2M service accounts)
        existing_usernames = {u.get("username", "").lower() for u in raw_users}

        # Add only M2M clients that are NOT already in the IdP listing
        added = 0
        for doc in m2m_docs:
            client_id = doc.get("client_id", "")
            name = doc.get("name", client_id)
            if name.lower() in existing_usernames or client_id.lower() in existing_usernames:
                continue
            raw_users.append(
                {
                    "id": client_id,
                    "username": name,
                    "email": f"{client_id}@service-account.local",
                    "firstName": None,
                    "lastName": None,
                    "enabled": doc.get("enabled", True),
                    "groups": doc.get("groups", []),
                }
            )
            added += 1

        logger.debug(
            f"[LIST_USERS] Added {added} M2M clients from MongoDB (skipped {len(m2m_docs) - added} duplicates)"
        )
    except Exception as e:
        logger.warning(f"Failed to retrieve M2M clients from MongoDB: {e}")
        # Don't fail the entire operation if MongoDB query fails

    summaries = [
        UserSummary(
            id=user.get("id", ""),
            username=user.get("username", ""),
            email=user.get("email"),
            firstName=user.get("firstName"),
            lastName=user.get("lastName"),
            enabled=user.get("enabled", True),
            groups=user.get("groups", []),
        )
        for user in raw_users
    ]
    return UserListResponse(users=summaries, total=len(summaries))


@router.post("/iam/users/m2m")
async def management_create_m2m_user(
    payload: M2MAccountRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Create a service account client and return its credentials (admin only).

    Emits a distinct audit event when the service account is created directly
    into an administrator-tier group.
    """
    _require_admin(user_context)

    iam = get_iam_manager()

    try:
        result = await iam.create_service_account(
            client_id=payload.name,
            groups=payload.groups,
            description=payload.description,
        )

        # Store M2M client in MongoDB for all providers (authorization database)
        try:
            from datetime import datetime
            from os import environ

            db = await get_documentdb_client()
            collection = db["idp_m2m_clients"]

            provider = environ.get("AUTH_PROVIDER", "keycloak").lower()

            client_doc = {
                "client_id": result.get("client_id"),
                "name": payload.name,
                "description": payload.description,
                "groups": payload.groups,
                "enabled": True,
                "provider": provider,
                "idp_app_id": result.get("okta_app_id") or result.get("client_id"),
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }

            await collection.insert_one(client_doc)
            client_id_val = result.get("client_id", "")
            masked_client_id = f"{client_id_val[:8]}..." if client_id_val else "<none>"
            logger.info(f"Stored M2M client in MongoDB: {masked_client_id} (provider: {provider})")
        except Exception as e:
            logger.warning(f"Failed to store M2M client in MongoDB: {e}")
            # Don't fail the entire operation if MongoDB storage fails

    except Exception as exc:
        raise _translate_iam_error(exc) from exc

    await audit_admin_grant(request, payload.name, payload.groups, operation="create")

    return result


@router.post("/iam/users/human")
async def management_create_human_user(
    payload: HumanUserRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Create a human user and assign groups (admin only).

    Emits a distinct audit event when the new account is created directly into
    an administrator-tier group.
    """
    _require_admin(user_context)

    iam = get_iam_manager()

    try:
        user_doc = await iam.create_human_user(
            username=payload.username,
            email=payload.email,
            first_name=payload.first_name,
            last_name=payload.last_name,
            groups=payload.groups,
            password=payload.password,
        )
    except Exception as exc:
        raise _translate_iam_error(exc) from exc

    await audit_admin_grant(
        request,
        user_doc.get("username", payload.username),
        user_doc.get("groups", payload.groups),
        operation="create",
    )

    return UserSummary(
        id=user_doc.get("id", ""),
        username=user_doc.get("username", payload.username),
        email=user_doc.get("email"),
        firstName=user_doc.get("firstName"),
        lastName=user_doc.get("lastName"),
        enabled=user_doc.get("enabled", True),
        groups=user_doc.get("groups", payload.groups),
    )


@router.delete("/iam/users/{username}", response_model=UserDeleteResponse)
async def management_delete_user(
    username: str,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Delete a user by username (admin only).

    Intra-admin safety guards (applied before any deletion):
    - An admin may not delete their own account (self-deletion guard).
    - The last remaining administrator may not be deleted (lockout guard).
    Both fail closed: an inability to determine the admin population refuses
    the delete rather than allowing it.

    The user's records stay in the registry and keep their enabled state; the
    response lists them in ``owned_assets``. The user's ``idp_user_groups`` row
    is removed so a later account with the same name does not inherit it.
    """
    _require_admin(user_context)

    # Guard 1: self-deletion. Reject an admin deleting their own account.
    if admin_safety.is_self_target(user_context.get("username"), username):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot delete your own account.",
        )

    # Guard 2: last-admin lockout. Refuse deleting the final administrator.
    try:
        await admin_safety.assert_not_last_admin(username)
    except AdminSafetyError as exc:
        raise _admin_safety_http(exc) from exc

    owned = await _owned_assets_or_empty(username)
    idp_deleted, idp_skip_reason = await _delete_from_idp(username)
    mongo_deleted = await _remove_m2m_client(username, idp_deleted)
    group_row_removed = await _remove_user_group_row(username)

    if not idp_deleted and not mongo_deleted and not group_row_removed:
        raise HTTPException(
            status_code=400,
            detail=f"User or M2M account '{username}' not found",
        )

    if mongo_deleted:
        M2M_ORPHAN_CLEANUPS_TOTAL.labels(idp_had_record=str(idp_deleted).lower()).inc()
    description = f"Deleted user '{username}'"
    if mongo_deleted and not idp_deleted:
        description = (
            f"M2M orphan cleanup: removed '{username}' from MongoDB "
            f"idp_m2m_clients (not present in IdP)"
        )
    set_audit_action(
        request,
        operation="delete",
        resource_type="user",
        resource_id=username,
        description=description,
        idp_skip_reason=idp_skip_reason,
        metadata={"owned_assets": len(owned), "group_store_row_removed": group_row_removed},
    )
    logger.info(
        f"Deleted user '{username}': {len(owned)} owned records kept, "
        f"group row removed={group_row_removed}"
    )
    return UserDeleteResponse(
        username=username,
        owned_assets=owned,
        group_store_row_removed=group_row_removed,
    )


@router.patch("/iam/users/{username}/groups", response_model=UpdateUserGroupsResponse)
async def management_update_user_groups(
    username: str,
    payload: UpdateUserGroupsRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Update a user's group memberships (admin only).

    This endpoint calculates the diff between current and desired groups,
    then adds or removes group memberships as needed.

    For M2M accounts (service accounts), updates the DocumentDB record directly.
    For human users, delegates to the IdP manager.

    Intra-admin safety:
    - A group update that would strip the last administrator of every
      admin-conferring group is refused (fail closed).
    - A distinct audit event is emitted whenever the resulting group set
      confers administrator-tier access.
    """
    from datetime import datetime

    _require_admin(user_context)

    # Last-admin demotion guard: refuse a group change that would leave the
    # deployment with zero administrators. Runs before any mutation and fails
    # closed if the admin population cannot be determined.
    try:
        await admin_safety.would_remove_last_admin_via_groups(username, payload.groups)
    except AdminSafetyError as exc:
        raise _admin_safety_http(exc) from exc

    # Check if this is an M2M account by looking it up in DocumentDB
    try:
        db = await get_documentdb_client()
        collection = db["idp_m2m_clients"]

        # Try to find M2M client by name (username is the name for M2M accounts in the UI)
        m2m_doc = await collection.find_one({"name": username})

        if m2m_doc:
            # This is an M2M account - update DocumentDB directly
            logger.info(f"Updating groups for M2M account: {username}")

            current_groups = m2m_doc.get("groups", [])
            new_groups = payload.groups

            added = list(set(new_groups) - set(current_groups))
            removed = list(set(current_groups) - set(new_groups))

            # Update the groups in DocumentDB
            await collection.update_one(
                {"name": username},
                {
                    "$set": {
                        "groups": new_groups,
                        "updated_at": datetime.utcnow(),
                    }
                },
            )

            logger.info(f"Updated M2M account {username}: added {added}, removed {removed}")

            await audit_admin_grant(request, username, new_groups, operation="update")

            return UpdateUserGroupsResponse(
                username=username,
                groups=new_groups,
                added=added,
                removed=removed,
            )
    except Exception as e:
        logger.warning(f"Error checking/updating M2M account in DocumentDB: {e}")
        # Continue to IdP update if DocumentDB check fails

    # If not an M2M account, update through IdP. The IdP manager computes the
    # add/remove diff against the user's current memberships, so groups that
    # are unchanged (including local-only scopes that happen to be in the
    # payload) never touch the IdP. Only *new* additions hit the IdP, and if
    # one of those doesn't exist there we surface a 400 with a helpful message
    # pointing the operator at the correct "map an existing IdP group via
    # group_mappings" workflow (see issue #946).
    iam = get_iam_manager()

    try:
        result = await iam.update_user_groups(
            username=username,
            groups=payload.groups,
        )
    except Exception as exc:
        detail = str(exc).lower()
        if "group" in detail and "not found" in detail:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Cannot assign user '{username}' to a group that does "
                    "not exist in the identity provider. If this is a "
                    "local-only group (created with 'Create in identity "
                    "provider' unchecked), add the user to the IdP group "
                    "referenced in the scope's group_mappings instead. "
                    f"Underlying error: {exc}"
                ),
            ) from exc
        raise _translate_iam_error(exc) from exc

    await audit_admin_grant(
        request, username, result.get("groups", payload.groups), operation="update"
    )

    return UpdateUserGroupsResponse(
        username=result.get("username", username),
        groups=result.get("groups", []),
        added=result.get("added", []),
        removed=result.get("removed", []),
    )


@router.get("/iam/groups", response_model=GroupListResponse)
async def management_list_groups(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """List IAM groups from the configured identity provider and local-only
    scope documents (admin only).

    Local-only groups (created with `create_in_idp=False`, see issue #946) live
    only in the MongoDB `scopes` collection and are invisible to the IdP.
    This handler merges the IdP list with any MongoDB scope documents that
    don't appear in the IdP response so every UI picker sees them.
    """
    _require_admin(user_context)

    iam = get_iam_manager()

    # An IdP failure (missing permission, outage) must not hide the groups the
    # registry tracks itself, so continue with an empty IdP list. The merge
    # below then returns every scope document as a local-only group.
    try:
        raw_groups = await iam.list_groups()
    except Exception as exc:
        logger.warning("Failed to list IAM groups from the IdP: %s", exc)
        raw_groups = []

    # Cross-reference with MongoDB scope documents.
    # scope_service.list_groups() also eagerly backfills any legacy docs
    # missing the is_idp_managed flag (see DocumentDBScopeRepository.list_groups).
    scope_groups_map: dict = {}
    try:
        scope_groups = await scope_service.list_groups()
        for name, meta in scope_groups.items():
            if isinstance(meta, dict):
                scope_groups_map[name] = meta
    except Exception as exc:
        logger.warning(
            "Could not cross-reference scope docs for is_idp_managed: %s",
            exc,
        )

    summaries: list[GroupSummary] = []
    idp_names: set[str] = set()
    for group in raw_groups:
        name = group.get("name", "")
        idp_names.add(name)
        scope_meta = scope_groups_map.get(name, {})
        summaries.append(
            GroupSummary(
                id=group.get("id", ""),
                name=name,
                path=group.get("path", ""),
                attributes=group.get("attributes"),
                is_idp_managed=scope_meta.get("is_idp_managed"),
            )
        )

    # Append local-only groups (present in MongoDB scopes, absent from IdP).
    # Synthesize id/path using the scope name, mirroring the create path.
    local_only: list[GroupSummary] = []
    for name, scope_meta in scope_groups_map.items():
        if name in idp_names:
            continue
        description = scope_meta.get("description") if isinstance(scope_meta, dict) else None
        local_only.append(
            GroupSummary(
                id=name,
                name=name,
                path=f"/{name}",
                attributes={"description": [description]} if description else None,
                is_idp_managed=scope_meta.get("is_idp_managed", False),
            )
        )
        logger.debug(
            "iam_groups_list_local_only_included scope=%s is_idp_managed=%s",
            name,
            scope_meta.get("is_idp_managed", False),
        )

    local_only.sort(key=lambda summary: summary.name)
    summaries.extend(local_only)

    return GroupListResponse(groups=summaries, total=len(summaries))


@router.post("/iam/groups", response_model=GroupSummary)
async def management_create_group(
    payload: GroupCreateRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Create a new group in the identity provider and/or MongoDB (admin only).

    When create_in_idp is True, creates in both the configured
    identity provider and MongoDB scopes collection.
    When create_in_idp is False, creates only in MongoDB scopes collection
    and persists `is_idp_managed=False` so subsequent PATCH/DELETE do not
    call the IdP (see issue #946).
    """
    _require_admin(user_context)

    iam = get_iam_manager()

    # Extract create_in_idp from scope_config (frontend sends it there)
    create_in_idp = False  # default: do not create in IdP
    if payload.scope_config is not None:
        create_in_idp = payload.scope_config.create_in_idp
    logger.debug(
        "create_in_idp=%s for group '%s' (from scope_config)",
        create_in_idp,
        payload.name,
    )

    set_audit_action(
        request,
        operation="create",
        resource_type="group",
        resource_id=payload.name,
        description=f"Create group '{payload.name}'",
        idp_skip_reason=None if create_in_idp else "local_only",
    )

    try:
        result = {}
        group_mapping_id = payload.name  # default for local-only groups

        # The scope write below upserts, so a create that names an existing
        # scope replaces it. Check it cannot strip the last admin before
        # touching the IdP.
        server_access, ui_permissions, agent_access = _scope_config_for_create(payload)
        try:
            await admin_safety.assert_scope_update_keeps_an_admin(
                payload.name, ui_permissions, [group_mapping_id]
            )
        except AdminSafetyError as exc:
            raise _admin_safety_http(exc) from exc

        # Step 1: Create group in identity provider (only if requested)
        if create_in_idp:
            result = await iam.create_group(
                group_name=payload.name,
                description=payload.description or "",
            )

            # For Entra ID: use Object ID for group mapping
            # For Keycloak/Okta: use group name
            provider = AUTH_PROVIDER.lower()
            if provider == "entra":
                group_mapping_id = result.get("id", payload.name)
        else:
            # Local-only group: build a result dict without calling IdP
            result = {
                "id": payload.name,
                "name": payload.name,
                "path": f"/{payload.name}",
                "attributes": {"description": [payload.description or ""]},
            }
            logger.info(
                "Group '%s' created locally only (create_in_idp=False)",
                payload.name,
            )

        # Step 2: Create in MongoDB scopes collection (always).
        import_success = await scope_service.import_group(
            scope_name=payload.name,
            description=payload.description or "",
            group_mappings=[group_mapping_id],
            server_access=server_access,
            ui_permissions=ui_permissions,
            agent_access=agent_access,
            is_idp_managed=create_in_idp,
            # Admin-gated route (_require_admin above): allowed to write
            # admin-conferring ui_permissions.
            allow_privileged=True,
        )

        if not import_success:
            # import_group refused the write (e.g. the reserved-wildcard
            # guard on server: "*"/"all", or the privileged-write guard).
            # Surface an actionable 400 instead of a success response that
            # persisted nothing.
            logger.warning(
                "Group %s in IdP but scope write was refused for: %s",
                "created" if create_in_idp else "skipped",
                payload.name,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Scope '{payload.name}' was not saved: the scope service "
                    "refused the configuration. Wildcard server_access entries "
                    '(server: "*" or "all") cannot be created here; grant '
                    'broad UI visibility via ui_permissions ("all") instead.'
                ),
            )

        # Propagate the change to the auth server so it takes effect without
        # a restart, mirroring the CLI import path (server_routes.py).
        # Non-fatal: the auth server also picks scopes up on its next reload.
        reloaded = await scope_service.trigger_auth_server_reload()
        if not reloaded:
            logger.warning(
                "Scope '%s' persisted but auth-server reload failed; "
                "change will take effect on next auth-server restart.",
                payload.name,
            )

        return GroupSummary(
            id=result.get("id", ""),
            name=result.get("name", ""),
            path=result.get("path", ""),
            attributes=result.get("attributes"),
            is_idp_managed=create_in_idp,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to create group: %s", exc)
        detail = str(exc).lower()

        if "already exists" in detail:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        raise _translate_iam_error(exc) from exc


@router.delete("/iam/groups/{group_name}", response_model=GroupDeleteResponse)
async def management_delete_group(
    group_name: str,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Delete a group (admin only).

    Behavior (see issue #946):
    - is_idp_managed=False: IdP call is skipped entirely.
    - is_idp_managed=True and IdP 403/404: non-fatal fall-through; MongoDB
      deletion proceeds; audit entry includes idp_skip_reason.
    - Any other IdP error: propagates as before (502).
    """
    _require_admin(user_context)

    set_audit_action(
        request,
        operation="delete",
        resource_type="group",
        resource_id=group_name,
        description=f"Delete group '{group_name}'",
    )

    iam = get_iam_manager()
    skip_reason: str | None = None

    try:
        existing_group = await scope_service.get_group(group_name)
        is_idp_managed = True
        if existing_group is not None:
            is_idp_managed = bool(existing_group.get("is_idp_managed", True))

        # Refuse a delete that removes the last admin, before the IdP call.
        try:
            await admin_safety.assert_scope_delete_keeps_an_admin(
                group_name, idp_group_removed=is_idp_managed
            )
        except AdminSafetyError as exc:
            raise _admin_safety_http(exc) from exc

        if is_idp_managed:
            try:
                await iam.delete_group(group_name=group_name)
            except IdPNotFoundError as idp_exc:
                logger.info(
                    "iam_idp_fallthrough operation=delete resource=%s "
                    "status=404 reason=not_found detail=%s",
                    group_name,
                    idp_exc,
                )
                skip_reason = "not_found"
            except IdPForbiddenError as idp_exc:
                logger.warning(
                    "iam_idp_fallthrough operation=delete resource=%s "
                    "status=403 reason=forbidden detail=%s",
                    group_name,
                    idp_exc,
                )
                skip_reason = "forbidden"
        else:
            logger.info(
                "iam_idp_skipped operation=delete resource=%s reason=local_only",
                group_name,
            )
            skip_reason = "local_only"

        if skip_reason is not None:
            set_audit_action(
                request,
                operation="delete",
                resource_type="group",
                resource_id=group_name,
                description=(f"Delete group '{group_name}' - IdP call skipped ({skip_reason})"),
                idp_skip_reason=skip_reason,
            )

        # Step 2: Delete from MongoDB scopes collection
        delete_success = await scope_service.delete_group(
            group_name=group_name, remove_from_mappings=True
        )

        if not delete_success:
            logger.warning(
                "Group deleted from IdP but failed to delete from MongoDB: %s",
                group_name,
            )
        else:
            # Propagate the deletion to the auth server so the scope stops
            # being honored without a restart, mirroring the CLI import path.
            # Non-fatal: the auth server also reloads scopes on restart.
            reloaded = await scope_service.trigger_auth_server_reload()
            if not reloaded:
                logger.warning(
                    "Scope '%s' deleted but auth-server reload failed; "
                    "removal will take effect on next auth-server restart.",
                    group_name,
                )

        return GroupDeleteResponse(name=group_name)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to delete group: %s", exc)
        detail = str(exc).lower()

        if "not found" in detail:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found",
            ) from exc

        raise _translate_iam_error(exc) from exc


@router.get("/iam/groups/{group_name}", response_model=GroupDetailResponse)
async def management_get_group(
    group_name: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    Get detailed information about a group (admin only).

    Returns both identity provider data and MongoDB scope data.
    """
    _require_admin(user_context)

    try:
        # Get group details from MongoDB scopes
        group_data = await scope_service.get_group(group_name)

        if not group_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found",
            )

        return GroupDetailResponse(
            id=group_data.get("id", ""),
            name=group_data.get("name", group_name),
            path=group_data.get("path"),
            description=group_data.get("description"),
            server_access=group_data.get("server_access"),
            group_mappings=group_data.get("group_mappings"),
            ui_permissions=group_data.get("ui_permissions"),
            agent_access=group_data.get("agent_access"),
            is_idp_managed=group_data.get("is_idp_managed", True),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.error("Failed to get group: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to get group details",
        ) from exc


@router.patch("/iam/groups/{group_name}", response_model=GroupDetailResponse)
async def management_update_group(
    group_name: str,
    payload: GroupUpdateRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Update a group's properties and scope configuration (admin only).

    Behavior (see issue #946):
    - is_idp_managed=False: IdP call is skipped entirely. MongoDB update
      proceeds. The flag is preserved across edits.
    - is_idp_managed=True and IdP 403/404: non-fatal fall-through; MongoDB
      update proceeds; audit entry includes idp_skip_reason.
    """
    _require_admin(user_context)

    set_audit_action(
        request,
        operation="update",
        resource_type="group",
        resource_id=group_name,
        description=f"Update group '{group_name}'",
    )

    iam = get_iam_manager()
    skip_reason: str | None = None

    try:
        # Step 1: Get existing group data.
        # This also lazily backfills is_idp_managed for legacy documents.
        existing_group = await scope_service.get_group(group_name)
        if not existing_group:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found",
            )

        is_idp_managed = bool(existing_group.get("is_idp_managed", True))

        # Step 2: Build the document the write will store and refuse one
        # that strips the last admin-conferring grant, BEFORE any IdP change,
        # so a refusal leaves the IdP and the scope store in step.
        server_access, ui_permissions, group_mappings, agent_access = _scope_config_for_update(
            payload, existing_group, group_name
        )
        try:
            await admin_safety.assert_scope_update_keeps_an_admin(
                group_name, ui_permissions, group_mappings
            )
        except AdminSafetyError as exc:
            raise _admin_safety_http(exc) from exc

        # Step 3: Update group in identity provider (description only),
        # gated on is_idp_managed. Catch typed IdP errors as non-fatal.
        if payload.description is not None and is_idp_managed:
            try:
                await iam.update_group(
                    group_name=group_name,
                    description=payload.description,
                )
            except IdPNotFoundError as idp_exc:
                logger.info(
                    "iam_idp_fallthrough operation=update resource=%s "
                    "status=404 reason=not_found detail=%s",
                    group_name,
                    idp_exc,
                )
                skip_reason = "not_found"
            except IdPForbiddenError as idp_exc:
                logger.warning(
                    "iam_idp_fallthrough operation=update resource=%s "
                    "status=403 reason=forbidden detail=%s",
                    group_name,
                    idp_exc,
                )
                skip_reason = "forbidden"
        elif payload.description is not None:
            logger.info(
                "iam_idp_skipped operation=update resource=%s reason=local_only",
                group_name,
            )
            skip_reason = "local_only"

        if skip_reason is not None:
            set_audit_action(
                request,
                operation="update",
                resource_type="group",
                resource_id=group_name,
                description=(f"Update group '{group_name}' - IdP call skipped ({skip_reason})"),
                idp_skip_reason=skip_reason,
            )

        # Step 4: Update in MongoDB scopes collection.
        # Use import_group to update the scope data.
        # Preserve is_idp_managed across edits (import_group replaces the whole doc).
        import_success = await scope_service.import_group(
            scope_name=group_name,
            description=payload.description
            if payload.description is not None
            else existing_group.get("description", ""),
            server_access=server_access,
            group_mappings=group_mappings,
            ui_permissions=ui_permissions,
            agent_access=agent_access,
            is_idp_managed=is_idp_managed,
            # Admin-gated route (_require_admin above): allowed to write
            # admin-conferring ui_permissions.
            allow_privileged=True,
        )

        if not import_success:
            # import_group refused the write (reserved-wildcard guard or
            # privileged-write guard). Surface an actionable 400 instead of
            # a success response that persisted nothing.
            logger.warning(
                "Group updated in IdP but scope write was refused for: %s",
                group_name,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Scope '{group_name}' was not updated: the scope service "
                    "refused the configuration. Wildcard server_access entries "
                    '(server: "*" or "all") cannot be added here (a group may '
                    "keep one it already has, unchanged); grant "
                    'broad UI visibility via ui_permissions ("all") instead.'
                ),
            )

        # Propagate the change to the auth server so it takes effect without
        # a restart, mirroring the CLI import path (server_routes.py).
        # Non-fatal: the auth server also picks scopes up on its next reload.
        reloaded = await scope_service.trigger_auth_server_reload()
        if not reloaded:
            logger.warning(
                "Scope '%s' persisted but auth-server reload failed; "
                "change will take effect on next auth-server restart.",
                group_name,
            )

        # Step 4: Fetch and return updated group details
        group_data = await scope_service.get_group(group_name)

        if not group_data:
            # Fall back to basic response if scope data not available
            return GroupDetailResponse(
                id="",
                name=group_name,
                description=payload.description,
                is_idp_managed=is_idp_managed,
            )

        return GroupDetailResponse(
            id=group_data.get("id", ""),
            name=group_data.get("name", group_name),
            path=group_data.get("path"),
            description=group_data.get("description"),
            server_access=group_data.get("server_access"),
            group_mappings=group_data.get("group_mappings"),
            ui_permissions=group_data.get("ui_permissions"),
            agent_access=group_data.get("agent_access"),
            is_idp_managed=group_data.get("is_idp_managed", True),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to update group: %s", exc)
        detail = str(exc).lower()

        if "not found" in detail:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found",
            ) from exc

        raise _translate_iam_error(exc) from exc
