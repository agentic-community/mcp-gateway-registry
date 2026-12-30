import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from typing import Annotated, Any

import httpx
from fastapi import (
    APIRouter,
    Depends,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ..audit import set_audit_action
from ..audit.request_id import sanitize_correlation_id
from ..auth.asset_permissions import (
    VIEW_ALL_CONNECT_CONFIG_DENIED,
    can_view_all,
    user_has_asset_permission,
)
from ..auth.csrf import (
    generate_csrf_token,
    verify_csrf_token_flexible,
    verify_csrf_token_header_only,
)
from ..auth.dependencies import enhanced_auth, nginx_proxied_auth
from ..auth.internal import validate_internal_auth
from ..auth.ownership import (
    OWNER_ID_FIELD,
    OWNER_PROVIDER_FIELD,
    owner_fields_for_create,
    strip_owner_fields,
)
from ..auth.session_cookie import (
    SessionCookie,
    request_session_cookie,
)
from ..auth.tool_filter import filter_tools_for_user
from ..common.log_redaction import redact_mapping, redact_url
from ..constants import VALID_AUTH_SCHEMES, DeploymentType, HealthStatus
from ..core.config import DeploymentMode, settings
from ..core.mcp_apps import count_mcp_app_tools
from ..core.metrics import ASSET_ID_SUPPLIED_TOTAL
from ..core.schemas import (
    AuthCredentialUpdateRequest,
    OAuthBackendConfigRequest,
    OAuthDiscoveryConfigRequest,
)
from ..exceptions import UrlValidationError
from ..schemas.registry_card import LifecycleStatus
from ..schemas.security import SecurityScanResult
from ..schemas.server_update_models import (
    SERVER_REGISTRANT_ONLY_FIELDS,
    ServerCardPatch,
    ServerUpdateRequest,
)
from ..services import admin_safety
from ..services._asset_id import (
    InvalidAssetIdError,
    check_caller_supplied_id_allowed,
    resolve_asset_id,
)
from ..services.admin_safety import AdminSafetyError
from ..services.canonical_export import redact_backend_urls, to_canonical
from ..services.lifecycle_events import (
    EnforcedStatusError,
    enforce_registration_status,
    fire_scan_complete_event,
    user_can_change_lifecycle_status,
)
from ..services.openapi_ownership import managed_openapi_slug
from ..services.registration_gate_service import check_registration_gate
from ..services.security_pending import tags_after_passing_scan
from ..services.security_scanner import (
    scan_credential_expected,
    security_scanner_service,
)
from ..services.server_scan_hold import hold_routes_enabled, route_scan_pending
from ..services.server_service import server_service
from ..services.tool_blocks import annotate_blocked_tools, hide_blocked_tools
from ..services.visibility import (
    can_skip_read_visibility,
    redact_oauth_config_for_non_owner,
    redact_scan_result_for_non_admin,
    redact_server_backend_fields,
    server_list_access,
    should_redact_backend_urls,
)
from ..services.webhook_service import send_registration_webhook
from ..utils.credential_encryption import (
    encrypt_credential_in_server_dict,
    strip_credentials_from_dict,
)
from ..utils.metadata import (
    flatten_metadata_to_text,
    parse_and_validate_metadata_fields,
    project_metadata,
)
from ..utils.metadata_limits import (
    MetadataLimitError,
    parse_metadata_json,
    validate_metadata_limits,
)
from ..utils.tool_list_hash import tool_list_hash
from ._etag_utils import parse_if_match, updated_ms, weak_etag_for_timestamp

logger = logging.getLogger(__name__)

router = APIRouter()

# The fields of a backend OAuth config that its stored client secret is bound to.
# A blank client_secret on save keeps the stored one only while these are unchanged.
BACKEND_OAUTH_SECRET_BINDING_FIELDS: tuple[str, ...] = (
    "token_url",
    "client_id",
    "scopes",
    "resource",
)


class RatingRequest(BaseModel):
    rating: int


# Templates
templates = Jinja2Templates(directory=settings.templates_dir)


def _require_admin(
    user_context: dict | None,
) -> None:
    """Verify the caller has admin permissions.

    Mirrors the gate used across the IAM management routes (see
    registry/api/management_routes.py:_require_admin). Used by the External API
    group-management endpoints, which are JWT mirrors of the admin-only
    /api/internal/* routes and must enforce the same admin requirement.

    Args:
        user_context: User context from authentication.

    Raises:
        HTTPException: 403 if the caller is not an admin.
    """
    if not (user_context and user_context.get("is_admin")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permissions are required for this operation",
        )


def _scan_destination_is_safe(
    server_info: dict,
) -> bool:
    """Re-validate the scan destination through the shared SSRF guard.

    The security scanner is an external process that opens its own connection
    to ``proxy_pass_url`` (and ``mcp_endpoint`` when set), so the registry's
    pinned guarded client cannot protect that outbound hop. A stored credential
    must therefore only be handed to the scanner once the destination has been
    re-validated at the moment of use: registration-time validation is not
    enough because ``proxy_pass_url`` is mutable after registration (an owner or
    a registration-time bypass could point it at a private/metadata address and
    then trigger a scan to leak the credential there). Validate every
    destination the scanner might reach and fail closed: if any is present and
    fails validation, the credential is not attached and the caller must not
    proceed with the credential.

    Returns:
        True only if every configured destination passes the PROXY_PROFILE
        SSRF guard. False (deny) on any validation failure or ambiguity.
    """
    from ..exceptions import UrlValidationError
    from ..utils.url_guard import PROXY_PROFILE, validate_url

    destinations = [
        server_info.get("proxy_pass_url"),
        server_info.get("mcp_endpoint"),
    ]
    checked_any = False
    for destination in destinations:
        if not destination:
            continue
        checked_any = True
        try:
            validate_url(destination, profile=PROXY_PROFILE)
        except UrlValidationError as e:
            logger.warning(
                "Refusing to attach stored credential for '%s': destination "
                "failed SSRF re-validation: %s",
                server_info.get("path", "unknown"),
                e,
            )
            return False
        except Exception as e:  # pragma: no cover - defensive, fail closed
            logger.warning(
                "Refusing to attach stored credential for '%s': destination validation error: %s",
                server_info.get("path", "unknown"),
                e,
            )
            return False

    if not checked_any:
        # No destination to validate means we cannot establish where the
        # credential would be sent -> fail closed rather than attach blindly.
        logger.warning(
            "Refusing to attach stored credential for '%s': no destination URL to validate",
            server_info.get("path", "unknown"),
        )
        return False

    return True


def _build_scan_headers_from_credentials(
    server_info: dict,
) -> str | None:
    """Build headers JSON for the security scanner from stored server credentials.

    Decrypts the stored credential and formats it as a JSON headers string
    that the scanner's _extract_bearer_token_from_headers() expects.

    The stored credential is only decrypted and attached after the scan
    destination is re-validated through the shared SSRF guard (see
    :func:`_scan_destination_is_safe`), so a destination that was mutated to a
    private/metadata address after registration cannot receive the credential.

    Args:
        server_info: Server info dict with include_credentials=True.

    Returns:
        JSON string with X-Authorization header, or None if no credentials or
        if the destination fails SSRF re-validation (fail closed).
    """
    auth_scheme = server_info.get("auth_scheme", "none")
    encrypted_credential = server_info.get("auth_credential_encrypted")

    if auth_scheme == "none" or not encrypted_credential:
        return None

    # Re-validate the destination at the moment of use, before decrypting or
    # attaching the credential. Fail closed: an unsafe destination gets no
    # credential (and the scan proceeds unauthenticated / is refused upstream).
    if not _scan_destination_is_safe(server_info):
        return None

    from ..utils.credential_encryption import decrypt_credential

    credential = decrypt_credential(encrypted_credential)
    if not credential:
        logger.warning(
            f"Could not decrypt credential for '{server_info.get('path', 'unknown')}'. "
            f"Security scan will proceed without auth."
        )
        return None

    if auth_scheme == "bearer":
        header_name = server_info.get("auth_header_name", "Authorization")
        headers_dict = {"X-Authorization": f"Bearer {credential}"}
        logger.info(
            f"Passing bearer token to security scanner for '{server_info.get('path', 'unknown')}'"
        )
        return json.dumps(headers_dict)
    elif auth_scheme == "api_key":
        header_name = server_info.get("auth_header_name", "X-API-Key")
        headers_dict = {"X-Authorization": f"Bearer {credential}"}
        logger.info(
            f"Passing API key as bearer token to security scanner for "
            f"'{server_info.get('path', 'unknown')}'"
        )
        return json.dumps(headers_dict)

    return None


async def _build_scan_auth_headers(server_info: dict) -> str | None:
    """Build scanner auth headers, preferring a resolved OAuth bearer.

    The MCP scanner subprocess extracts the bearer from an ``X-Authorization``
    header and sends it as ``Authorization: Bearer`` to the target. The scanner
    MUST authenticate with the SAME credential the registry uses for
    health/tool-discovery, so this delegates to :func:`backend_oauth.with_bearer`
    -- the single resolver chain, so the scan path can never drift from
    discovery. That chain resolves, in order: OAuth 2.0 client_credentials
    (``auth_scheme == 'oauth'``), a borrowed OAuth 2.1 discovery identity
    (``oauth_discovery``), then an ``obo_exchange`` machine token. Falls back to
    the static ``bearer``/``api_key`` header. Returns None (unauthenticated scan)
    only when nothing is configured.
    """
    from ..core import backend_oauth

    # Destination check FIRST, matching the static-credential builder it replaced. The
    # old path validated before decrypting; resolving first decrypts the stored
    # client_secret and POSTs the operator's token endpoint, so an attacker-registered
    # unsafe proxy_pass_url could drive a token mint even though the result would then
    # be withheld. No credential escapes either way -- but do not do the work, or the
    # mint, for a destination we are about to reject.
    if not _scan_destination_is_safe(server_info):
        return _build_scan_headers_from_credentials(server_info)

    resolved = await backend_oauth.with_bearer(server_info)
    token = resolved.get(backend_oauth.RESOLVED_BEARER_KEY)
    if token:
        return json.dumps({"X-Authorization": f"Bearer {token}"})

    # Say so before the scan runs. A designated identity that resolved nothing means
    # the scan goes out unauthenticated, the target 401s, and the scanner raises --
    # surfacing as "Security scan failed ... type=RuntimeError", which names neither
    # credentials nor this server's configuration. Anyone reading that error starts
    # from the wrong end. This line puts the cause immediately above it.
    if (server_info.get("oauth_discovery") or {}).get("enabled") and (
        server_info.get("auth_scheme") or "none"
    ) == "none":
        logger.warning(
            "security scan for %s will run UNAUTHENTICATED: a discovery identity is "
            "designated but not connected, so no credential resolved. Expect the scan "
            "to fail against a server that requires auth; reconnect the identity.",
            server_info.get("path") or server_info.get("service_path"),
        )

    # No OAuth/discovery token -> fall back to static bearer/api_key (or None).
    return _build_scan_headers_from_credentials(server_info)


def _normalize_health_status(raw_status: Any) -> Any:
    """Normalize a raw health status to a clean enum value for API responses.

    Local servers short-circuit (LOCAL is reported verbatim). Other strings
    go through the legacy substring cascade for backward compatibility with
    error messages baked into the status string. Non-string values pass
    through unchanged.
    """
    if not isinstance(raw_status, str):
        return raw_status
    if raw_status == HealthStatus.LOCAL:
        return HealthStatus.LOCAL
    lower = raw_status.lower()
    if "unhealthy" in lower or "error" in lower:
        return "unhealthy"
    if "healthy" in lower:
        return "healthy"
    if "disabled" in lower:
        return "disabled"
    if "checking" in lower:
        return "unknown"
    return raw_status


def _validate_visibility_and_groups(
    visibility: str,
    allowed_groups: str | None,
) -> tuple[str, list[str]]:
    """Validate visibility and parse allowed_groups for register/edit endpoints.

    Normalizes visibility, raises HTTPException(400) on invalid values, parses
    the comma-separated allowed_groups string into a list, and enforces that
    'group-restricted' visibility carries at least one group.

    Returns:
        Tuple of (normalized visibility, parsed allowed_groups list).
    """
    from ..utils.visibility import VALID_VISIBILITY_VALUES, _normalize_visibility

    normalized = _normalize_visibility(visibility)
    if normalized not in VALID_VISIBILITY_VALUES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid visibility value. Must be one of: {', '.join(VALID_VISIBILITY_VALUES)}",
        )

    allowed_groups_list: list[str] = []
    if allowed_groups:
        allowed_groups_list = [g.strip() for g in allowed_groups.split(",") if g.strip()]

    if normalized == "group-restricted" and not allowed_groups_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="group-restricted visibility requires at least one allowed_group",
        )

    return normalized, allowed_groups_list


def _coerce_metadata_to_dict(parsed_metadata: Any, path: str) -> dict[str, Any]:
    """Coerce parsed JSON metadata to a dict, with a warning on non-dict input.

    ServerInfo.metadata is declared dict[str, Any]; arrays / scalars / None
    all violate that invariant. PR #1175 fixed the None case for #1165; this
    helper extends it to every non-dict shape so storage stays consistent
    regardless of input. Non-dict input is silently coerced to {} (lenient,
    matching the PR's intent) and logged so the coercion is observable.
    """
    if isinstance(parsed_metadata, dict):
        return parsed_metadata
    logger.warning(
        "metadata for %s coerced to {}: expected JSON object, got %s",
        path,
        type(parsed_metadata).__name__,
    )
    return {}


def _metadata_limit_violation(
    metadata: dict[str, Any],
    path: str,
) -> str | None:
    """Return why ``metadata`` breaks the shared limits, or None if it fits.

    The form-based registration and edit routes parse metadata from a JSON
    string, so no Pydantic model sees it. Each calls this and answers 422 with
    the returned message (issue #1811). Decoding failures that are really limit
    violations come from ``_metadata_decode_violation`` instead.

    Args:
        metadata: The parsed metadata document.
        path: Server path, for the log line.

    Returns:
        The error message naming the broken limit, or None.
    """
    try:
        validate_metadata_limits(metadata)
    except MetadataLimitError as e:
        logger.warning("metadata for %s rejected: %s", path, e)
        return str(e)
    return None


def _metadata_decode_violation(
    error: MetadataLimitError,
    path: str,
) -> str:
    """Log and return the message for metadata JSON too deep to decode (#1811)."""
    logger.warning("metadata for %s rejected while decoding: %s", path, error)
    return str(error)


async def _apply_tool_visibility(
    server_info: dict,
    server_path: str,
    user_context: dict,
    *,
    endpoint: str,
    blocked_mode: str = "annotate",
) -> None:
    """Prune a single-server response's ``tool_list`` to the caller's allowlist.

    Mutates ``server_info`` in place so a caller with server access but a
    restricted tool set cannot read tool names outside that set on the
    single-server detail endpoints. Keeps ``num_tools`` consistent with the
    pruned list. Uses the same canonical helper as the server-listing and
    tool-catalog paths; admin / wildcard callers pass through unchanged and a
    missing/empty allowlist fails closed (empty list).

    Args:
        server_info: The server document being returned (mutated in place).
        server_path: The registered server path, used for the allowlist lookup.
        user_context: The authenticated caller's context.
        endpoint: Label for the tool-filter audit event.
        blocked_mode: How a security-blocked tool surfaces. "annotate" keeps the
            entry and marks it, for operator-facing responses the UI renders.
            "hide" drops it, for machine-readable descriptors like server.json
            whose purpose is telling a client what it may call.
    """
    raw_tools = server_info.get("tool_list")
    if not isinstance(raw_tools, list):
        return
    filtered = filter_tools_for_user(
        server_info.get("server_name", server_path),
        raw_tools,
        user_context or {},
        endpoint=endpoint,
        server_path=server_path,
    )
    # Safe to mutate: server_service.get_server_info() returns a fresh
    # per-request document (not a shared/cached dict), so this cannot poison a
    # cache or a concurrent request.
    # Security blocks surface differently by audience. An operator needs to see
    # that a tool is blocked and why, or nobody can act on it. A machine-readable
    # descriptor like server.json exists to tell a client what it may call, so a
    # blocked tool must not appear there at all.
    if blocked_mode == "hide":
        filtered = await hide_blocked_tools(server_path, filtered)
    else:
        filtered = await annotate_blocked_tools(server_path, filtered)
    server_info["tool_list"] = filtered
    # Keep the badge/count consistent with what is actually rendered.
    server_info["num_tools"] = len(filtered)
    server_info["num_mcp_app_tools"] = count_mcp_app_tools(filtered)


async def _build_versions_list(
    server_info: dict,
    current_version: str,
    current_status: str,
) -> list[dict]:
    """Build the multi-version routing list for a server response.

    Local (stdio) servers can't have multiple versions — the ServerInfo
    validator forbids it — so this returns an empty list for them. Callers
    typically expose the result as `versions if len(versions) > 1 else None`,
    which resolves to None for both single-version remote servers and all
    local servers.
    """
    if server_info.get("deployment") == DeploymentType.LOCAL:
        return []

    versions: list[dict] = [
        {
            "version": current_version,
            "proxy_pass_url": server_info.get("proxy_pass_url", ""),
            "status": current_status,
            "is_default": True,
        }
    ]

    for version_id in server_info.get("other_version_ids", []):
        version_info = await server_service.get_server_info(version_id)
        if version_info:
            versions.append(
                {
                    "version": version_info.get("version", "unknown"),
                    "proxy_pass_url": version_info.get("proxy_pass_url", ""),
                    "status": version_info.get("status", "stable"),
                    "is_default": False,
                }
            )

    return versions


def _parse_and_validate_custom_headers(
    raw: str | None,
    allow_empty_values: bool = False,
) -> list[dict] | None:
    """Parse and validate the custom_headers form field.

    Args:
        raw: JSON-encoded list of {name, value} objects, or None.
        allow_empty_values: If True (edit flow), empty value strings mean
            "preserve existing ciphertext by name."

    Returns:
        Validated list of {name, value} dicts, or None if input was None.

    Raises:
        HTTPException 400: for any parse or validation failure.
    """
    if raw is None:
        return None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON in custom_headers field",
        )

    if not isinstance(parsed, list):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="custom_headers must be a JSON array",
        )

    from ..constants import MAX_CUSTOM_HEADERS_PER_SERVER, RESERVED_CUSTOM_HEADER_NAMES
    from ..core.schemas import CustomHeader

    if len(parsed) > MAX_CUSTOM_HEADERS_PER_SERVER:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many custom headers: got {len(parsed)}, "
                f"maximum is {MAX_CUSTOM_HEADERS_PER_SERVER}"
            ),
        )

    validated: list[dict] = []
    seen_names: set[str] = set()
    for raw_entry in parsed:
        try:
            ch = CustomHeader(**raw_entry)
        except (TypeError, ValueError) as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid custom header: {e}",
            )

        if not allow_empty_values and ch.value == "":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Custom header '{ch.name}' has an empty value. Provide a non-empty value.",
            )

        lower = ch.name.lower()
        if lower in RESERVED_CUSTOM_HEADER_NAMES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Header '{ch.name}' is managed by the gateway and cannot be set "
                    f"as a custom header. Use the Backend Authentication (auth_scheme) "
                    f"field for authorization headers."
                ),
            )
        if lower in seen_names:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate custom header name: {ch.name}",
            )
        seen_names.add(lower)
        validated.append({"name": ch.name, "value": ch.value})

    # Re-run the storage-layer policy here so route validation cannot drift from
    # defensive validation performed immediately before encryption.
    from ..utils.credential_encryption import validate_custom_headers

    try:
        validate_custom_headers(validated, allow_empty_values=allow_empty_values)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid custom header: {exc}",
        ) from exc

    return validated


async def _disable_server_for_security(
    path: str,
    server_entry: dict,
) -> None:
    """Disable a server that failed its security scan.

    Turns the server off, reflects that in the search index, and marks the nginx
    config dirty so the route stops being served.

    Args:
        path: Server path, for example "/mcpgw".
        server_entry: Server metadata, passed to the search index.
    """
    from ..core.nginx_service import nginx_reload_scheduler
    from ..repositories.factory import get_search_repository

    await server_service.toggle_service(path, False)
    logger.warning(f"Disabled server {path} due to failed security scan")

    search_repo = get_search_repository()
    await search_repo.index_server(path, server_entry, is_enabled=False)

    nginx_reload_scheduler.mark_dirty()


async def _apply_unsafe_scan_decision(
    path: str,
    server_entry: dict,
    scan_result: Any,
    scan_config: Any,
) -> bool:
    """Act on a failed scan: block the unsafe tools, or disable the server.

    Callers must already have checked ``scan_config.block_unsafe_servers``.

    Args:
        path: Server path, for example "/context7".
        server_entry: Server metadata, passed to the search index on disable.
        scan_result: The completed scan, read for ``raw_output`` and ``scan_failed``.
        scan_config: Scan configuration carrying the two flags.

    Returns:
        True when the whole server was disabled.
    """
    blocked_tools: dict[str, Any] = {}
    # A scan that could not run has no tool_results, so reconciling it would read
    # "nothing is flagged any more" and clear every existing auto-block. Leave the
    # overrides as they are and fall through to the whole-server decision.
    if scan_config.allow_unsafe_servers and not scan_result.scan_failed:
        blocked_tools = await server_service.reconcile_security_blocks(path, scan_result.raw_output)

    if blocked_tools:
        # Opt-in path: the server stays enabled and only its unsafe tools are
        # blocked. auth_server rejects them on tools/call and hides them from
        # tools/list.
        logger.warning(
            f"Blocked {len(blocked_tools)} unsafe tool(s) on {path} instead of "
            f"disabling the server: {sorted(blocked_tools)}"
        )
        return False

    # Fail closed. Two ways to land here: the opt-in is off, or it is on but the
    # scan blamed no individual tool (a server-level finding). Staying enabled on
    # the second one would turn the opt-in into a silent bypass of
    # block_unsafe_servers.
    await _disable_server_for_security(path, server_entry)
    return True


async def _clear_server_security_pending(
    path: str,
    previous_scan: dict | None,
) -> bool:
    """Remove a scanner-set security-pending tag after a passing rescan (issue #2032).

    Writes only the tags field, from a full copy of the stored server, the same
    way tool discovery does, so nested secrets and the search index are intact.

    Args:
        path: The server path.
        previous_scan: The latest stored scan result from before this rescan.

    Returns:
        True when the tag was removed.
    """
    server_info = await server_service.get_server_info(path)
    if not server_info:
        return False
    new_tags = tags_after_passing_scan(server_info.get("tags"), previous_scan)
    if new_tags is None:
        return False
    updated = server_info.copy()
    updated["tags"] = new_tags
    await server_service.update_server(path, updated, updated_fields=["tags"])
    logger.info(f"Removed 'security-pending' from {path} after a passing rescan")
    return True


async def _add_server_security_pending(
    path: str,
) -> list[str] | None:
    """Add the security-pending tag to a server after a failed scan.

    Builds the write from a fresh read of the stored server, not from the
    snapshot the scan was started with. update_server() decides whether to
    re-pin the proxy target and clear upstream headers from the keys in the
    dict it is given, so a stale snapshot would persist values derived from an
    address that was changed while the scan ran. Only the tags field is written.

    Args:
        path: The server path.

    Returns:
        The stored tags after the write, or None when the server is gone or
        already carries the tag.
    """
    server_info = await server_service.get_server_info(path)
    if not server_info:
        logger.warning(f"Server {path} not found when adding 'security-pending'")
        return None
    tags = list(server_info.get("tags") or [])
    if "security-pending" in tags:
        return None
    tags.append("security-pending")
    updated = server_info.copy()
    updated["tags"] = tags
    await server_service.update_server(path, updated, updated_fields=["tags"])
    logger.info(f"Added 'security-pending' tag to {path}")
    return tags


def start_post_registration_tasks(
    path: str,
    proxy_pass_url: str,
    server_entry: dict,
    performed_by: str | None,
    headers_list: list | None = None,
    run_scan: bool = True,
    run_health_check: bool = True,
) -> None:
    """Start the background steps every server registration runs.

    The security scan, the immediate health check, and the registration
    webhook (issue #742). Used by POST /api/servers/register and by OpenAPI MCP
    servers (issue #2022), so both register a server the same way.
    """
    from ..health.service import health_service

    if run_scan:
        asyncio.create_task(
            _perform_security_scan_on_registration(path, proxy_pass_url, server_entry, headers_list)
        )
    if run_health_check:
        asyncio.create_task(health_service.perform_immediate_health_check(path))
    asyncio.create_task(
        send_registration_webhook(
            event_type="registration",
            registration_type="server",
            card_data=strip_credentials_from_dict(server_entry),
            performed_by=performed_by,
        )
    )


async def resume_pending_server_scans() -> None:
    """Recover just the interrupted holds. Existing unmarked records keep their routes."""
    if not hold_routes_enabled():
        return
    try:
        servers = await server_service.get_all_servers(
            include_inactive=True, exclude_tool_list=True
        )
    except Exception:
        logger.exception("Could not resume pending server scans. Their routes remain on hold.")
        return
    for path, server in servers.items():
        url = server.get("proxy_pass_url")
        if url and route_scan_pending(server):
            asyncio.create_task(_perform_security_scan_on_registration(path, url, server))


async def _finish_held_scan(
    path: str,
    server: dict,
    result: SecurityScanResult,
    previous_scan: dict | None = None,
) -> bool | None:
    """Return the disable decision or None if a newer registration or scan won."""
    disabled = await server_service.finish_route_scan(
        path, server, result, security_scanner_service.get_scan_config(), previous_scan
    )
    if disabled is not None:
        await security_scanner_service.save_scan_result(result)
    return disabled


def _registration_scan_error(
    path: str,
    url: str,
    exc: Exception,
) -> SecurityScanResult:
    """Also apply the scan failure setting to errors before the scanner starts."""
    return SecurityScanResult(
        server_path=path,
        server_url=redact_url(url),
        scan_timestamp=datetime.now(UTC).isoformat(),
        is_safe=False,
        scan_failed=True,
        error_message=f"Security scan failed ({type(exc).__name__})",
    )


async def _perform_security_scan_on_registration(
    path: str,
    proxy_pass_url: str,
    server_entry: dict,
    headers_list: list | None = None,
) -> None:
    """Perform security scan on newly registered server.

    Handles the complete security scan workflow including:
    - Running the security scan with configured analyzers
    - Adding security-pending tag if scan fails
    - Disabling server if configured and scan fails
    - Updating search index and regenerating Nginx config if server disabled

    All scan failures are non-fatal and will be logged but not raised.

    Args:
        path: Server path (e.g., /mcpgw)
        proxy_pass_url: URL to scan
        server_entry: Server metadata dictionary
        headers_list: Optional headers for authenticated endpoints
    """
    scan_config = security_scanner_service.get_scan_config()
    if not (scan_config.enabled and scan_config.scan_on_registration):
        return

    logger.info(f"Running security scan for newly registered server: {path}")

    try:
        # Scan what is stored, never the caller's snapshot. A caller that wrote with
        # updated_fields (PATCH) still holds its pre-write dict, so after a repoint
        # that dict carries the credential update_server just cleared, and the
        # scanner would send it to the new URL.
        stored = await server_service.get_server_info(path, include_credentials=True)
        if not stored:
            return
        held = route_scan_pending(stored)
        if route_scan_pending(server_entry) and not held:
            # An admin completed this scan before the background task started.
            return
        if held and stored.get("proxy_pass_url") != proxy_pass_url:
            # A newer registration has its own worker for the new address.
            return
        server_entry = stored
        proxy_pass_url = stored.get("proxy_pass_url") or proxy_pass_url
        headers_list = stored.get("headers") or None

        try:
            # Prepare headers if needed (for authenticated endpoints)
            headers_json = None
            if headers_list:
                headers_json = json.dumps(headers_list)

            # If no explicit headers, try to build from stored credentials
            if not headers_json:
                headers_json = await _build_scan_auth_headers(server_entry)

            # Run the security scan
            scan_result = await security_scanner_service.scan_server(
                server_url=proxy_pass_url,
                server_path=path,
                analyzers=scan_config.analyzers,
                api_key=scan_config.llm_api_key,
                headers=headers_json,
                timeout=scan_config.scan_timeout_seconds,
                mcp_endpoint=server_entry.get("mcp_endpoint"),
                credential_expected=scan_credential_expected(server_entry),
                persist=False,
            )
        except Exception as exc:
            if not held:
                raise
            scan_result = _registration_scan_error(path, proxy_pass_url, exc)

        if held:
            disabled = await _finish_held_scan(path, server_entry, scan_result)
            if disabled is not None:
                fire_scan_complete_event(
                    server_entry, scan_result, auto_disabled=disabled, registration_type="server"
                )
            return

        # A rescan of an unchanged backend started without a hold. Ignore it
        # if that backend was replaced or is now waiting for its own scan.
        latest = await server_service.get_server_info(path)
        if (
            not latest
            or route_scan_pending(latest)
            or (latest.get("proxy_pass_url") != server_entry.get("proxy_pass_url"))
        ):
            return
        await security_scanner_service.save_scan_result(scan_result)
        # Handle unsafe servers
        auto_disabled = False
        if not scan_result.is_safe:
            logger.warning(
                f"Server {path} failed security scan. "
                f"Critical: {scan_result.critical_issues}, High: {scan_result.high_severity}"
            )

            # Add security-pending tag if configured
            if scan_config.add_security_pending_tag:
                # server_entry is a snapshot taken before the scan, so the write
                # starts from the stored server instead (see the helper). The
                # snapshot still gets the tag, because the webhook and the
                # disable path below read it.
                stored_tags = await _add_server_security_pending(path)
                if stored_tags is not None:
                    server_entry["tags"] = stored_tags

            # Disable server if configured. A scan that could not complete is not
            # an unsafe verdict: scan_server() reports is_safe=False with zero
            # findings when it raises, so blocking on it would disable a server the
            # scanner never assessed. Servers that cannot be scanned anonymously
            # fail this way on every registration, which turns any edit to their
            # definition into an outage. Operators who want strictly fail-closed
            # registration can opt back in with block_on_scan_failure.
            if scan_config.block_unsafe_servers and (
                not scan_result.scan_failed or scan_config.block_on_scan_failure
            ):
                auto_disabled = await _apply_unsafe_scan_decision(
                    path,
                    server_entry,
                    scan_result,
                    scan_config,
                )
        else:
            logger.info(f"Server {path} passed security scan")
            # Same reason as the rescan path: a passing scan must still reconcile,
            # or a tool that stopped being flagged keeps its auto-block. Admin
            # decisions survive; scan-sourced entries this scan did not reproduce
            # are dropped.
            if scan_config.block_unsafe_servers and scan_config.allow_unsafe_servers:
                cleared = await server_service.reconcile_security_blocks(
                    path, scan_result.raw_output
                )
                if cleared:
                    logger.info(f"Server {path} passed; {len(cleared)} tool override(s) remain")

        # Emit scan_complete webhook (Issue #1330) on both safe and unsafe paths.
        fire_scan_complete_event(
            server_entry,
            scan_result,
            auto_disabled=auto_disabled,
            registration_type="server",
        )

    except Exception as e:
        logger.error(f"Security scan failed for path={path} type={type(e).__name__}")
        # Non-fatal error - server is registered but scan failed. Still notify
        # consumers so they are not left polling for a scan that never reports.
        fire_scan_complete_event(
            server_entry,
            None,
            scan_error=f"{type(e).__name__}: {e}",
            registration_type="server",
        )


def _refuse_openapi_managed(
    server_info: dict | None,
    action: str,
) -> None:
    """409 for a generic route that would change a server an OpenAPI MCP server owns (issue #2022).

    The OpenAPI MCP server service keeps this record in step with its own; a
    generic edit, replace or remove would leave the two out of step. Toggle,
    refresh, rescan, rating and the per-tool block stay allowed.
    """
    slug = managed_openapi_slug(server_info)
    if slug is None:
        return
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            f"{(server_info or {}).get('path')} belongs to OpenAPI MCP server '{slug}'; "
            f"{action} it under /api/openapi-servers/{slug}"
        ),
    )


def _keep_stored_owner(
    server_entry: dict[str, Any],
) -> dict[str, Any]:
    """Drop the owner fields from an overwrite payload, in place.

    ``update_server`` writes with ``$set``, so a field left out keeps its stored
    value. An overwrite therefore keeps the original ``registered_by`` and never
    writes an ``owner_id`` onto a record, whoever makes it.

    Args:
        server_entry: The registration payload about to overwrite a record.

    Returns:
        The same dict, without ``registered_by`` or the owner fields.
    """
    server_entry.pop("registered_by", None)
    return strip_owner_fields(server_entry)


def _is_server_owner_or_admin(
    server_info: dict[str, Any],
    user_context: dict[str, Any],
) -> bool:
    """Return True if the caller is an admin or the server's registered_by.

    A record with no registered_by is owned by nobody, so a non-admin is refused
    (fail closed), matching PUT and PATCH /servers/{path}.

    Args:
        server_info: The stored server record.
        user_context: The authenticated request context.

    Returns:
        True for an admin or the owner, False otherwise.
    """
    if user_context.get("is_admin"):
        return True
    owner = server_info.get("registered_by")
    if not owner:
        return False
    return owner == user_context.get("username")


def _require_server_owner_or_admin(
    server_info: dict[str, Any],
    user_context: dict[str, Any],
    action: str,
) -> None:
    """Refuse a non-admin who does not own the server.

    docs/scopes-mgmt.md requires scope AND ownership for a non-admin to modify or
    toggle a server. Callers check the scope first; this is the ownership half.

    Args:
        server_info: The stored server record.
        user_context: The authenticated request context.
        action: Verb for the log line and the 403 detail, such as "edit".

    Raises:
        HTTPException: 403 if the caller is neither an admin nor the owner.
    """
    if _is_server_owner_or_admin(server_info, user_context):
        return
    logger.warning(
        f"User {user_context.get('username')} attempted to {action} server "
        f"{server_info.get('path')} owned by {server_info.get('registered_by')}"
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=f"Only the server owner or an admin may {action} this server",
    )


def _is_federated_server(
    server_info: dict[str, Any],
) -> bool:
    """Return True if the server is synced from a peer registry or read-only."""
    sync_metadata = server_info.get("sync_metadata") or {}
    return bool(sync_metadata.get("is_federated") or sync_metadata.get("is_read_only"))


def _refuse_federated_server(
    server_info: dict[str, Any],
    user_context: dict[str, Any],
    path: str,
) -> None:
    """403 for a local edit of a server synced from a peer, matching PUT and PATCH.

    Args:
        server_info: The stored server record.
        user_context: The authenticated request context.
        path: The server path, for the log line and the detail.

    Raises:
        HTTPException: 403 if the server is federated or read-only.
    """
    if not _is_federated_server(server_info):
        return
    sync_metadata = server_info.get("sync_metadata") or {}
    source_peer = sync_metadata.get("source_peer_id", "unknown peer registry")
    logger.warning(
        f"User {user_context.get('username')} attempted to update federated server "
        f"{path} from {source_peer}"
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=(
            f"Server '{path}' is synced from {source_peer} and cannot be "
            f"updated locally. Update at the source registry, or remove "
            f"the peer federation."
        ),
    )


def _server_action_flags(
    path: str,
    server_info: dict[str, Any],
    user_context: dict[str, Any],
) -> dict[str, bool]:
    """Return whether the caller may edit and toggle this server.

    Mirrors the checks in edit_server_submit and the toggle routes, so the UI can
    show a button exactly when the route would accept it. The access check is
    repeated here because a read-only admin (view_all) lists servers they cannot
    access, and the routes refuse those.

    Args:
        path: The server path.
        server_info: The stored (unredacted) server record.
        user_context: The authenticated request context.

    Returns:
        A dict with boolean ``can_edit`` and ``can_toggle``.
    """
    from ..services.server_service import path_in_accessible_servers

    server_name = server_info.get("server_name", "")
    owner_ok = _is_server_owner_or_admin(server_info, user_context)
    if not user_context.get("is_admin"):
        if not path_in_accessible_servers(path, user_context.get("accessible_servers") or []):
            owner_ok = False

    can_toggle = owner_ok and user_has_asset_permission(
        "server", "toggle", server_name, user_context
    )

    can_edit = owner_ok
    if _is_federated_server(server_info):
        can_edit = False
    if managed_openapi_slug(server_info) is not None:
        can_edit = False
    if server_info.get("deployment") == DeploymentType.LOCAL:
        if not user_context.get("is_admin"):
            can_edit = False
    elif not user_has_asset_permission("server", "modify", server_name, user_context):
        can_edit = False

    return {"can_edit": bool(can_edit), "can_toggle": bool(can_toggle)}


async def _edit_clears_stored_credentials(
    service_path: str,
    updated_entry: dict[str, Any],
) -> bool:
    """Return True if saving ``updated_entry`` will clear stored credentials.

    Runs the same repoint helper update_server runs, on a copy of the payload,
    so the edit response can tell the user and the two cannot disagree.

    Args:
        service_path: The server path being edited.
        updated_entry: The edit payload about to be written.

    Returns:
        True when an outbound URL changes and the stored record has custom
        headers, a credential, a backend OAuth config or OBO egress to clear.
    """
    from ..schemas.proxy_mixin import (
        clear_backend_credentials_on_repoint,
        outbound_target_changed,
    )

    stored = await server_service.get_server_info(service_path, include_credentials=True) or {}
    merged = {**stored, **updated_entry}
    if not outbound_target_changed(stored, merged):
        return False
    if stored.get("custom_headers_encrypted"):
        return True
    return bool(clear_backend_credentials_on_repoint(dict(updated_entry), stored, merged))


@router.get("/", response_class=HTMLResponse)
async def read_root(
    request: Request,
    query: str | None = None,
    session: SessionCookie = None,
):
    """Main dashboard page showing services based on user permissions."""
    # Check authentication first and redirect if not authenticated
    if not session:
        logger.info("No session cookie at root route, redirecting to login")
        # A refused duplicate gets both variants expired by
        # SessionCookieIsolationMiddleware.
        return RedirectResponse(url="/login", status_code=302)

    try:
        # Get user context
        user_context = await enhanced_auth(request, session)
    except HTTPException as e:
        logger.info(f"Authentication failed at root route: {e.detail}, redirecting to login")
        return RedirectResponse(url="/login", status_code=302)

    from ..auth.dependencies import user_has_ui_permission_for_service

    # Helper function for templates
    def can_perform_action(permission: str, service_name: str) -> bool:
        """Check if user has UI permission for a specific service"""
        return user_has_ui_permission_for_service(
            permission, service_name, user_context.get("ui_permissions", {})
        )

    service_data = []
    search_query = query.lower() if query else ""

    # Get servers based on user permissions. Admins and view_all holders
    # (issue #2099) see every server; this is a read.
    sees_every_server = can_skip_read_visibility(user_context)
    if sees_every_server:
        all_servers = await server_service.get_all_servers()
        logger.info(
            f"Admin user {user_context['username']} accessing all {len(all_servers)} servers"
        )
    else:
        # Filtered users see only accessible servers
        all_servers = await server_service.get_all_servers_with_permissions(
            user_context["accessible_servers"]
        )
        total_server_count = await server_service.count_servers()
        logger.info(
            f"User {user_context['username']} accessing {len(all_servers)} of {total_server_count} total servers"
        )

    sorted_server_paths = sorted(all_servers.keys(), key=lambda p: all_servers[p]["server_name"])

    # One rule for every server list and health feed (see server_list_access).
    list_access = server_list_access(user_context, honor_view_all=True)
    accessible_services = user_context.get("accessible_services", [])
    # Per-user authorization policy (accessible services, UI permissions, scopes)
    # is a verbose trace, kept at DEBUG: this runs on the list-servers path and
    # dumps the caller's full authz policy, which must not land in logs at INFO.
    logger.debug(f"User {user_context['username']} accessible_services: {accessible_services}")
    logger.debug(
        f"User {user_context['username']} ui_permissions: {user_context.get('ui_permissions', {})}"
    )
    logger.debug(f"User {user_context['username']} scopes: {user_context.get('scopes', [])}")

    for path in sorted_server_paths:
        server_info = all_servers[path]
        server_name = server_info["server_name"]
        # Check if user can list this service
        if not list_access.allows(path):
            logger.debug(
                f"Filtering out service '{server_name}' (path={path}) - user doesn't have list_service permission"
            )
            continue

        # Include description, tags, and metadata in search
        server_metadata = server_info.get("metadata", {})
        metadata_text = flatten_metadata_to_text(server_metadata) if server_metadata else ""
        searchable_text = (
            f"{server_name.lower()} "
            f"{server_info.get('description', '').lower()} "
            f"{' '.join(server_info.get('tags', []))} "
            f"{metadata_text.lower()}"
        )
        if not search_query or search_query in searchable_text:
            # Fetch enabled status before health check to avoid race condition (Issue #612)
            is_enabled = server_info.get("is_enabled", False)

            # Get real health status from health service
            from ..health.service import health_service

            health_data = health_service._get_service_health_data(
                path,
                {**server_info, "is_enabled": is_enabled},
            )

            normalized_status = _normalize_health_status(health_data["status"])

            service_data.append(
                {
                    "display_name": server_name,
                    "path": path,
                    "description": server_info.get("description", ""),
                    "proxy_pass_url": server_info.get("proxy_pass_url", ""),
                    "is_enabled": is_enabled,
                    "tags": server_info.get("tags", []),
                    "num_tools": server_info.get("num_tools", 0),
                    "license": server_info.get("license", "N/A"),
                    "health_status": normalized_status,
                    "last_checked_iso": health_data["last_checked_iso"],
                    "mcp_endpoint": server_info.get("mcp_endpoint"),
                    **_server_action_flags(path, server_info, user_context),
                }
            )
            # Keep internal backend URLs out of the non-admin render context in
            # with-gateway mode, matching the JSON read endpoints.
            if should_redact_backend_urls(user_context):
                redact_server_backend_fields(service_data[-1])

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "services": service_data,
            "username": user_context["username"],
            "user_context": user_context,  # Pass full user context to template
            "can_perform_action": can_perform_action,  # Helper function for permission checks
            "csrf_token": (
                generate_csrf_token(user_context["session_id"])
                if user_context.get("session_id")
                else ""
            ),
        },
    )


@router.get("/servers")
async def get_servers_json(
    request: Request,
    query: str | None = Query(
        None,
        description="Lexical substring search across server name, description, tags, and metadata",
    ),
    limit: int = Query(20, ge=1, le=2000, description="Number of servers to return (max 2000)"),
    offset: int = Query(0, ge=0, description="Number of servers to skip"),
    include_tools: bool = Query(
        True,
        description=(
            "Include the per-server tool_list in the response. Set false to omit "
            "tool schemas and skip per-server tool filtering for a smaller, faster "
            "response (num_tools is still returned). Defaults to True for API "
            "compatibility."
        ),
    ),
    status_filter: str | None = Query(
        None,
        alias="status",
        description=(
            "Filter by exact lifecycle status: active, beta, draft, deprecated. "
            "'active' also matches servers with no status field. Omit for default "
            "behavior (active and beta shown; draft and deprecated excluded)."
        ),
    ),
    metadata_fields: list[str] | None = Query(
        None,
        description=(
            "Comma-separated metadata field paths to include (dot-notation for nested). "
            "Example: 'owner,config.region'. Only the listed metadata fields are returned; "
            "all other metadata keys are omitted. Omit to return full metadata."
        ),
    ),
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """Get servers data as JSON for React frontend and external API.

    Uses lexical (substring) search, not hybrid/semantic. For vector-based
    search, use POST /api/search/semantic instead.

    Each server includes a boolean `security_scan_pending`. While it is true,
    the gateway holds the route until the registration scan finishes and
    `security_scan` is null to avoid showing a previous backend's result.

    When ``include_tools`` is False, the heavy per-server ``tool_list`` is
    omitted (empty list) and the per-user ``filter_tools_for_user()`` pass is
    skipped. ``num_tools`` falls back to the stored count on the server doc,
    which matches the filtered count for unrestricted users (the dashboard's
    primary caller).
    """
    # The query is free text a user typed, so it is only logged behind the flag
    # (issue #1752). DEBUG is a verbosity choice, not consent to log user text.
    logger.debug(f"get_servers_json called: limit={limit}, offset={offset}")
    if query and settings.search_log_query_text:
        logger.info("get_servers_json query text: %r", query)

    # Set audit action for server list
    set_audit_action(request, "list", "server", description="List all servers")

    # Diagnostics: user_context can carry credential material, so redact before
    # logging even at DEBUG.
    logger.debug(f"[GET_SERVERS_DEBUG] user_context (redacted): {redact_mapping(user_context)}")
    if user_context:
        logger.debug(f"[GET_SERVERS_DEBUG] Username: {user_context.get('username', 'NOT PRESENT')}")
        logger.debug(f"[GET_SERVERS_DEBUG] Scopes: {user_context.get('scopes', 'NOT PRESENT')}")
        logger.debug(
            f"[GET_SERVERS_DEBUG] Auth method: {user_context.get('auth_method', 'NOT PRESENT')}"
        )

    # Validate the optional lifecycle status filter (Issue #1330).
    if status_filter is not None:
        valid_statuses = {s.value for s in LifecycleStatus}
        status_filter = status_filter.lower().strip()
        if status_filter not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Invalid status '{status_filter}'. "
                    f"Must be one of: {', '.join(sorted(valid_statuses))}"
                ),
            )

    service_data = []
    search_query = query.lower() if query else ""

    # Parse and validate metadata_fields projection (Issue #1277)
    _metadata_paths = parse_and_validate_metadata_fields(metadata_fields)

    # One rule for every server list and health feed (see server_list_access).
    list_access = server_list_access(user_context, honor_view_all=True)
    accessible_servers_list = user_context.get("accessible_servers", []) if user_context else []
    # The fallback pre-fetch keeps its own input: admins and view_all holders
    # (issue #2099) load every server, everyone else loads their scoped servers.
    sees_every_server = can_skip_read_visibility(user_context)
    # Unrestricted means no server is filtered out of this caller's list.
    is_unrestricted = list_access.sees_every_server
    # Redaction decision is per-request (admin + deployment mode), so compute
    # it once rather than per server row.
    redact_backend = should_redact_backend_urls(user_context)
    # A status filter is a field filter: force the fallback path so it applies
    # uniformly for both restricted and unrestricted users (Issue #1330).
    has_field_filters = bool(query) or status_filter is not None

    # Dual-path pagination:
    # - Fast path: DB-level skip/limit for unrestricted users without field filters
    # - Fallback: full fetch + Python filter + slice for restricted users or when field filters active
    if is_unrestricted and not has_field_filters:
        # FAST PATH: DB-level pagination -- correct because no servers are filtered out
        # and no field filters need a full scan for accurate total_count
        all_servers, db_total = await server_service.get_servers_paginated(
            skip=offset,
            limit=limit,
            exclude_tool_list=not include_tools,
            metadata_paths=_metadata_paths,
        )
    else:
        # FALLBACK PATH: full fetch needed
        if sees_every_server:
            all_servers = await server_service.get_all_servers(exclude_tool_list=not include_tools)
        else:
            all_servers = await server_service.get_all_servers_with_permissions(
                accessible_servers_list,
                exclude_tool_list=not include_tools,
            )

    sorted_server_paths = sorted(all_servers.keys(), key=lambda p: all_servers[p]["server_name"])

    # Bulk-load security-scan summaries once (path -> {scan_failed, severity counts})
    # so each card can colour its shield icon from the list payload. Previously each
    # ServerCard fetched /servers/{path}/security-scan on mount, an N+1 over the page.
    scan_summaries = await security_scanner_service.get_scan_summaries()

    for path in sorted_server_paths:
        server_info = all_servers[path]
        server_name = server_info["server_name"]
        # Check if user can list this service
        if not list_access.allows(path):
            continue

        # Exact lifecycle status filter (Issue #1330). Missing status is treated
        # as 'active', consistent with _build_status_filter in search.
        if status_filter is not None:
            server_status = (server_info.get("status") or "active").lower()
            if server_status != status_filter:
                continue

        # Include description, tags, and metadata in search
        server_metadata = server_info.get("metadata", {})
        metadata_text = flatten_metadata_to_text(server_metadata) if server_metadata else ""
        searchable_text = (
            f"{server_name.lower()} "
            f"{server_info.get('description', '').lower()} "
            f"{' '.join(server_info.get('tags', []))} "
            f"{metadata_text.lower()}"
        )
        if not search_query or search_query in searchable_text:
            # Fetch enabled status before health check to avoid race condition (Issue #612)
            is_enabled = server_info.get("is_enabled", False)

            # Get real health status from health service
            from ..health.service import health_service

            health_data = health_service._get_service_health_data(
                path,
                {**server_info, "is_enabled": is_enabled},
            )

            normalized_status = _normalize_health_status(health_data["status"])

            # Build versions list if this server has other versions.
            # Local (stdio) servers don't support multi-version routing — the
            # ServerInfo validator forbids `versions` for them, so the response
            # mirrors that: no synthesized versions block.
            current_version = server_info.get("version", "v1.0.0")
            current_status = server_info.get("status", "stable")
            versions = await _build_versions_list(server_info, current_version, current_status)

            # Issue #1026: prune the tool list to what this user can see and
            # use the same filtered list for both num_tools and tool_list so
            # the badge matches what's rendered.
            #
            # When include_tools is False (dashboard list view), skip the
            # per-server filter pass entirely and don't serialize tool schemas.
            # num_tools falls back to the stored count, which equals the
            # filtered count for unrestricted users (the dashboard caller).
            if include_tools:
                _filtered_tools = await annotate_blocked_tools(
                    path,
                    filter_tools_for_user(
                        server_name,
                        server_info.get("tool_list") or [],
                        user_context or {},
                        endpoint="servers",
                        server_path=path,
                    ),
                )
                # num_tools stays the visible count. A blocked tool is still
                # listed (marked), so it still counts; the UI greys it instead of
                # implying the server lost a tool.
                _num_tools = len(_filtered_tools)
                # Same rule for the MCP App badge: count only the UI tools this
                # user can see, so the badge matches the tools modal.
                _num_mcp_app_tools = count_mcp_app_tools(_filtered_tools)
            else:
                _filtered_tools = []
                _num_tools = server_info.get("num_tools", 0)
                _num_mcp_app_tools = server_info.get("num_mcp_app_tools", 0)
            service_data.append(
                {
                    "id": server_info.get("id"),
                    "display_name": server_name,
                    "path": path,
                    "description": server_info.get("description", ""),
                    "proxy_pass_url": server_info.get("proxy_pass_url", ""),
                    "is_enabled": is_enabled,
                    "tags": server_info.get("tags", []),
                    "num_tools": _num_tools,
                    # MCP Apps: tools that open an interactive page. Per-user when
                    # the tool list was loaded, else the count the health check stored.
                    "num_mcp_app_tools": _num_mcp_app_tools,
                    "license": server_info.get("license", "N/A"),
                    "health_status": normalized_status,
                    "last_checked_iso": health_data["last_checked_iso"],
                    "mcp_endpoint": server_info.get("mcp_endpoint"),
                    "metadata": project_metadata(server_info.get("metadata", {}), _metadata_paths),
                    "version": current_version,
                    "versions": versions if len(versions) > 1 else None,
                    "default_version": current_version,
                    "mcp_server_version": server_info.get("mcp_server_version"),
                    "mcp_server_version_previous": server_info.get("mcp_server_version_previous"),
                    "mcp_server_version_updated_at": server_info.get(
                        "mcp_server_version_updated_at"
                    ),
                    # Tool drift detection (issue #2050): changes whenever any
                    # tool's definition changes, so a client can skip a re-read.
                    "tool_list_hash": server_info.get("tool_list_hash"),
                    "tool_list_changed_at": server_info.get("tool_list_changed_at"),
                    "sync_metadata": server_info.get("sync_metadata"),
                    # Whether this caller may edit or toggle the server, computed by
                    # the same checks the edit and toggle routes run.
                    **_server_action_flags(path, server_info, user_context),
                    # ARD discovery imports (issue #1296): link to the source's
                    # original descriptor (server.json) so a client can resolve +
                    # connect at the source. None for local/non-ARD servers.
                    "record_kind": server_info.get("record_kind"),
                    "ard_source_url": server_info.get("ard_source_url"),
                    "auth_scheme": server_info.get("auth_scheme", "none"),
                    "auth_header_name": server_info.get("auth_header_name"),
                    "tool_list": _filtered_tools,
                    # Access control. Default absent to "public" for servers
                    # stored before the write-side fix always persisted the
                    # field (#1181). Matches the convention used by agents,
                    # search, and federation responses.
                    "visibility": server_info.get("visibility") or "public",
                    # Federation and lifecycle metadata
                    "status": server_info.get("status", "active"),
                    "provider_organization": (
                        server_info.get("provider", {}).get("organization")
                        if isinstance(server_info.get("provider"), dict)
                        else None
                    ),
                    "provider_url": (
                        server_info.get("provider", {}).get("url")
                        if isinstance(server_info.get("provider"), dict)
                        else None
                    ),
                    "source_created_at": server_info.get("source_created_at"),
                    "source_updated_at": server_info.get("source_updated_at"),
                    "registered_at": server_info.get("registered_at"),
                    "updated_at": server_info.get("updated_at"),
                    "ans_metadata": server_info.get("ans_metadata"),
                    "num_stars": server_info.get("num_stars", 0),
                    "rating_details": server_info.get("rating_details", []),
                    # Lightweight scan summary for the shield icon (None if unscanned).
                    # Full scan detail is still fetched lazily when the user opens it.
                    "security_scan_pending": route_scan_pending(server_info),
                    "security_scan": None
                    if route_scan_pending(server_info)
                    else scan_summaries.get(path),
                    # Local-server fields
                    "deployment": server_info.get("deployment", "remote"),
                    "local_runtime": server_info.get("local_runtime"),
                    "registered_by": server_info.get("registered_by"),
                    "owner_id": server_info.get("owner_id"),
                    "owner_provider": server_info.get("owner_provider"),
                }
            )
            # Strip internal backend URLs (top-level and per-version) for
            # non-admins in with-gateway mode, matching GET /servers/{path}.
            if redact_backend:
                redact_server_backend_fields(service_data[-1])

    # Compute pagination metadata
    if is_unrestricted and not has_field_filters:
        # Fast path: total from DB, servers already paginated
        total_count = db_total
        page_services = service_data
    else:
        # Fallback path: slice the fully-filtered list
        total_count = len(service_data)
        page_services = service_data[offset : offset + limit]

    has_next = (offset + limit) < total_count

    return {
        "servers": page_services,
        "total_count": total_count,
        "limit": limit,
        "offset": offset,
        "has_next": has_next,
    }


@router.post("/toggle/{service_path:path}")
async def toggle_service_route(
    request: Request,
    service_path: str,
    enabled: Annotated[str | None, Form()] = None,
    user_context: Annotated[dict, Depends(enhanced_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Toggle a service on/off (requires toggle_service UI permission)."""
    from ..health.service import health_service

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    service_name = server_info["server_name"]

    # Check if user has toggle_service permission for this specific service
    if not user_has_asset_permission("server", "toggle", service_name, user_context):
        logger.warning(
            f"User {user_context['username']} attempted to toggle service {service_name} without toggle_service permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to toggle {service_name}",
        )

    # For non-admin users, check if they have access to this specific server
    if not user_context["is_admin"]:
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            logger.warning(
                f"User {user_context['username']} attempted to toggle service {service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    _require_server_owner_or_admin(server_info, user_context, "toggle")

    new_state = enabled == "on"
    success = await server_service.toggle_service(service_path, new_state)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to toggle service")

    server_name = server_info["server_name"]
    logger.info(
        f"Toggled '{server_name}' ({service_path}) to {new_state} by user '{user_context['username']}'"
    )

    # If enabling, perform immediate health check.
    # Note: avoid shadowing fastapi.status (imported at module level) — use
    # health_status as the local variable so future raise HTTPException calls
    # below can still use status.HTTP_*.
    health_status = "disabled"
    last_checked_iso = None
    if new_state:
        logger.info(f"Performing immediate health check for {service_path} upon toggle ON...")
        try:
            (
                health_status,
                last_checked_dt,
            ) = await health_service.perform_immediate_health_check(service_path)
            last_checked_iso = last_checked_dt.isoformat() if last_checked_dt else None
            logger.info(
                f"Immediate health check for {service_path} completed. Status: {health_status}"
            )
        except Exception as e:
            logger.error(f"ERROR during immediate health check for {service_path}: {e}")
            health_status = f"error: immediate check failed ({type(e).__name__})"
    else:
        # When disabling, set status to disabled
        health_status = "disabled"
        logger.info(f"Service {service_path} toggled OFF. Status set to disabled.")

    # Update DocumentDB search index with new enabled state so semantic search
    # reflects the toggle immediately (pre-existing gap: toggle did not re-index).
    from ..repositories.factory import get_search_repository

    search_repo = get_search_repository()
    await search_repo.index_server(service_path, server_info, new_state)

    # Flush nginx config immediately (toggle must take effect before response)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()
    await nginx_reload_scheduler.flush_now()

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(service_path)

    return JSONResponse(
        status_code=200,
        content={
            "message": f"Toggle request for {service_path} processed.",
            "service_path": service_path,
            "new_enabled_state": new_state,
            "status": health_status,
            "last_checked_iso": last_checked_iso,
            "num_tools": server_info.get("num_tools", 0),
        },
    )


class ToolTogglePayload(BaseModel):
    """Body for the per-tool enable/disable toggle."""

    tool_name: str
    enabled: bool


async def _toggle_tool_impl(
    service_path: str,
    payload: "ToolTogglePayload",
    user_context: dict,
) -> dict:
    """Block or unblock a single tool. Shared by the UI and API routes.

    This repo exposes each mutation twice: a session-authenticated route the UI
    calls, and an API sibling that accepts a bearer token. Those siblings have
    drifted on authorization before, with the API copy skipping a check the UI
    copy enforced, so both call this one function and neither can diverge.

    Uses the same toggle_service permission as the server-level toggle; there is
    no separate per-tool permission.

    Args:
        service_path: Server path, normalised to a leading slash by the caller.
        payload: The tool name and its desired enabled state.
        user_context: The authenticated caller.

    Returns:
        ``{"tool_name": ..., "enabled": ...}``

    Raises:
        HTTPException: 404 unknown server, 403 no permission or no access,
            400 unknown tool or unusable override key, 500 write failure.
    """
    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    service_name = server_info["server_name"]

    if not user_has_asset_permission("server", "toggle", service_name, user_context):
        logger.warning(
            f"User {user_context['username']} attempted to toggle a tool on {service_name} "
            f"without toggle_service permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to toggle {service_name}",
        )

    if not user_context["is_admin"]:
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    _require_server_owner_or_admin(server_info, user_context, "toggle")

    # The tool must actually exist on this server. This also keeps arbitrary
    # strings out of the tool_overrides map.
    tool_names = {
        t.get("name") for t in (server_info.get("tool_list") or []) if isinstance(t, dict)
    }
    if payload.tool_name not in tool_names:
        raise HTTPException(
            status_code=400,
            detail=f"Tool '{payload.tool_name}' not found on server",
        )

    # Tool names become Mongo field keys; "." and a leading "$" would be
    # written somewhere the read side never looks (a silent fail-open).
    if not server_service.is_safe_override_key(payload.tool_name):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Tool '{payload.tool_name}' cannot be toggled: names containing '.' "
                f"or starting with '$' are unsupported as override keys"
            ),
        )

    blocked = not payload.enabled
    success = await server_service.set_tool_blocked(
        service_path,
        payload.tool_name,
        blocked,
        source="admin",
        reason=None if payload.enabled else "Disabled by admin",
        updated_by=user_context["username"],
    )
    if not success:
        raise HTTPException(status_code=500, detail="Failed to update tool state")

    logger.info(
        f"Tool '{payload.tool_name}' on '{service_name}' ({service_path}) set to "
        f"{'enabled' if payload.enabled else 'blocked'} by user '{user_context['username']}'"
    )
    return {"tool_name": payload.tool_name, "enabled": payload.enabled}


@router.post("/toggle-tool/{service_path:path}")
async def toggle_tool_route(
    request: Request,
    service_path: str,
    payload: ToolTogglePayload,
    user_context: Annotated[dict, Depends(enhanced_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Block or unblock a single tool on a server (session-authenticated, for the UI)."""
    if not service_path.startswith("/"):
        service_path = "/" + service_path
    return await _toggle_tool_impl(service_path, payload, user_context)


@router.post("/servers/toggle-tool/{service_path:path}")
async def toggle_tool_api(
    service_path: str,
    payload: ToolTogglePayload,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Block or unblock a single tool on a server (bearer-token API sibling).

    Same behaviour and same authorization as POST /api/toggle-tool/{path}; only
    the authentication dependency differs, matching how /api/servers/toggle
    relates to /api/toggle/{path}. Needed because the CLI and registry_client
    authenticate with a token, which enhanced_auth does not accept.
    """
    if not service_path.startswith("/"):
        service_path = "/" + service_path
    return await _toggle_tool_impl(service_path, payload, user_context)


# --- Registration deduplication ---


from ..schemas.duplicate_check_models import (
    DuplicateCheckResult,
    ServerDuplicateCheckRequest,
)
from ..services.duplicate_check_service import get_duplicate_check_service


def _normalize_server_path(path: str) -> str:
    """Normalize a server path to canonical form.

    Ensures leading slash and strips a trailing slash unless the path is
    just "/". Used by PUT/PATCH server endpoints so callers can pass
    path with or without slashes.

    Args:
        path: Raw path from the URL.

    Returns:
        Canonical path string.
    """
    if not path.startswith("/"):
        path = "/" + path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path


def _build_provider_entry(
    provider_organization: str | None,
    provider_url: str | None,
) -> dict[str, Any] | None:
    """Build the nested provider object from the two provider form fields.

    The pair is optional as a whole but meaningless half-filled: per the A2A
    specification, and per ``AgentProvider``'s own required fields, a provider
    that is present must carry both an organization and a URL.

    A blank or whitespace-only field counts as absent. An HTML form submits an
    empty string for a field the user left alone, so treating ``""`` as a value
    would store a provider with an empty organization -- valid to Pydantic,
    useless to a reader.

    Args:
        provider_organization: Raw ``provider_organization`` form field.
        provider_url: Raw ``provider_url`` form field.

    Returns:
        The serialized provider object, or None when neither field was supplied
        so the caller omits ``provider`` entirely.

    Raises:
        HTTPException: 400 naming the missing field when exactly one is given.
            Building ``AgentProvider`` with a None field raises a Pydantic
            ValidationError that no handler catches, which surfaces as a 500
            with nothing to indicate which field was at fault (issue #1651).
    """
    from ..schemas.agent_models import AgentProvider

    organization = (provider_organization or "").strip() or None
    url = (provider_url or "").strip() or None

    if organization is None and url is None:
        return None

    if organization is None or url is None:
        missing = "provider_organization" if organization is None else "provider_url"
        supplied = "provider_url" if organization is None else "provider_organization"
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"'{missing}' is required when '{supplied}' is supplied. "
                f"Provider organization and URL must be given together, or both left empty."
            ),
        )

    return AgentProvider(organization=organization, url=url).model_dump()


def _to_dt(value: Any) -> datetime | None:
    """Coerce a stored timestamp value into a datetime.

    Server documents may carry timestamps as either ISO-8601 strings
    (with optional trailing 'Z') or pre-parsed datetime instances,
    depending on the storage backend. ETag/If-Match comparisons need a
    datetime, so this helper normalises both forms.

    Args:
        value: The stored timestamp value (string, datetime, or None).

    Returns:
        A datetime, or None if the input is None or unparseable.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _check_server_permission(
    action: str,
    server_name: str,
    user_context: dict[str, Any],
) -> None:
    """Check whether the user may perform ``action`` on a server.

    Takes a logical ACTION (list/create/modify/delete/toggle/health_check) and
    resolves it to the server scope via the canonical asset-permission map, so
    the enforced scope is always the correct one for the server family. Mirrors
    `_check_agent_permission` in agent_routes.py.

    Args:
        action: Logical server action (e.g. "modify", "toggle", "delete").
        server_name: Display name of the server, used for the 403 detail and the
            per-resource grant match.
        user_context: Authenticated user context.

    Raises:
        HTTPException: 403 if the user lacks the permission.
    """
    if not user_has_asset_permission("server", action, server_name, user_context):
        logger.warning(
            f"User {user_context.get('username')} attempted to {action} "
            f"server {server_name} without permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to {action} server {server_name}",
        )


def _check_lifecycle_status_permission(
    server_name: str,
    user_context: dict[str, Any],
) -> None:
    """Check whether the user may change a server's lifecycle status (Issue #1330).

    Lifecycle promotion/deprecation is gated separately from modify_service so a
    scope can allow ordinary metadata edits without allowing status changes.
    Admins always pass (existing admin scopes predate this permission); other
    users need the 'change_lifecycle_status' UI permission for the server.

    Args:
        server_name: Display name of the server, used for the 403 detail.
        user_context: Authenticated user context.

    Raises:
        HTTPException: 403 if the user may not change lifecycle status.
    """
    if user_can_change_lifecycle_status(server_name, user_context):
        return

    logger.warning(
        f"User {user_context.get('username')} attempted to change lifecycle status "
        f"of server {server_name} without change_lifecycle_status permission"
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=(
            f"You do not have permission to change the lifecycle status of "
            f"{server_name}. This action requires the 'change_lifecycle_status' "
            f"permission, which is typically granted to admins."
        ),
    )


def _merge_server_update(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, Any]:
    """Layer an incoming update over an existing server, re-pinning read-only fields.

    Used by both PUT and PATCH handlers. Defence-in-depth: even if the
    Pydantic models accept a registrant-only field, this helper restores
    the stored value before persistence. Tag-shaped CSV strings are
    normalised to lists so downstream search/index code stays simple.

    Args:
        existing: Server dict fetched from storage (with credentials).
        incoming: Incoming update dict (already validated).

    Returns:
        A new merged dict; ``existing`` and ``incoming`` are not mutated.
    """
    merged: dict[str, Any] = {**existing, **incoming}

    # Re-pin every registrant-only field from the existing record.
    for field in SERVER_REGISTRANT_ONLY_FIELDS:
        if field in existing:
            merged[field] = existing[field]
        else:
            merged.pop(field, None)

    # Normalise CSV-shaped tag fields to lists for downstream consistency.
    for tag_field in ("tags", "external_tags"):
        value = merged.get(tag_field)
        if isinstance(value, str):
            merged[tag_field] = [t.strip() for t in value.split(",") if t.strip()]

    merged["updated_at"] = datetime.now(UTC).isoformat()
    return merged


def _check_register_permission(
    user_context: dict | None,
    *,
    is_local: bool,
) -> None:
    """Apply the same permission gate as register_service.

    Mirrors register_service exactly:
      - local registrations require is_admin
      - remote registrations require ui_permissions.register_service
        to be non-empty (admins normally have register_service: ["all"]
        anyway).
    """
    if not user_context:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to register new services",
        )
    if is_local:
        if not user_context.get("is_admin"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Local server registration requires admin privileges",
            )
        return
    register_perms = (user_context.get("ui_permissions") or {}).get("register_service") or []
    if not register_perms:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to register new services",
        )


@router.post(
    "/servers/check-duplicates",
    response_model=DuplicateCheckResult,
    summary="Check whether a server registration would duplicate an existing one",
)
async def check_server_duplicates(
    payload: ServerDuplicateCheckRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
) -> DuplicateCheckResult:
    """Advisory duplicate check for server registrations.

    Always returns 200; the response shape signals matches via
    ``collision_with`` (exact-URL hit) and ``advisory_matches``
    (similarity hits). The endpoint does not block registration —
    callers are free to proceed even when matches are returned.
    """
    _check_register_permission(user_context, is_local=False)

    if not payload.name.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="name must not be blank",
        )

    service = get_duplicate_check_service()
    return await service.check(
        name=payload.name,
        description=payload.description,
        identity_url=payload.proxy_pass_url,
        self_path=payload.self_path,
        user_context=user_context,
    )


@router.post("/register")
async def register_service(
    request: Request,
    name: Annotated[str, Form()],
    description: Annotated[str, Form()],
    path: Annotated[str, Form()],
    proxy_pass_url: Annotated[str | None, Form()] = None,
    tags: Annotated[str, Form()] = "",
    num_tools: Annotated[int, Form()] = 0,
    license_str: Annotated[str, Form(alias="license")] = "N/A",
    mcp_endpoint: Annotated[str | None, Form()] = None,
    sse_endpoint: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form()] = None,
    id: Annotated[str | None, Form()] = None,
    visibility: Annotated[str, Form()] = "public",
    allowed_groups: Annotated[str | None, Form()] = None,
    auth_scheme: Annotated[str, Form()] = "none",
    auth_credential: Annotated[str | None, Form()] = None,
    auth_header_name: Annotated[str | None, Form()] = None,
    custom_headers: Annotated[str | None, Form()] = None,
    service_status: Annotated[str | None, Form(alias="status")] = None,
    provider_organization: Annotated[str | None, Form()] = None,
    provider_url: Annotated[str | None, Form()] = None,
    source_created_at: Annotated[str | None, Form()] = None,
    source_updated_at: Annotated[str | None, Form()] = None,
    deployment: Annotated[str, Form()] = "remote",
    local_runtime: Annotated[str | None, Form()] = None,
    oauth_client_id: Annotated[str | None, Form()] = None,
    append_mcp_path: Annotated[bool | None, Form()] = None,
    user_context: Annotated[dict, Depends(enhanced_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Register a new service (requires register_service UI permission).

    Supports both deployment types:
    - Remote (default): proxy_pass_url required, registry proxies HTTP requests.
    - Local: local_runtime JSON required (admin-only). Registry stores
      the launch recipe for stdio MCP servers; it does NOT execute the server.

    The local_runtime field is a JSON-encoded string (same convention as metadata):
        {"type": "npx", "package": "@acme/mcp", "version": "1.0.0",
         "args": [...], "env": {...}, "required_env": [...]}
    """
    from ..health.service import health_service
    from ..utils.local_runtime_validation import (
        add_unpinned_warning_tag,
        parse_and_validate_local_runtime,
        validate_deployment_shape,
    )

    if deployment not in ("remote", "local"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="deployment must be 'remote' or 'local'",
        )

    is_local = deployment == DeploymentType.LOCAL

    # Permission check
    if is_local:
        # Local registration distributes executable launch recipes to developer
        # machines
        if not user_context.get("is_admin"):
            logger.warning(
                f"User {user_context['username']} attempted local registration without admin"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Local server registration requires admin privileges",
            )
    else:
        # Standard remote permission check.
        ui_permissions = user_context.get("ui_permissions", {})
        register_permissions = ui_permissions.get("register_service", [])
        if not register_permissions:
            logger.warning(
                f"User {user_context['username']} attempted to register service without "
                f"register_service permission"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to register new services",
            )

    logger.info(
        f"Service registration request from user '{user_context['username']}' "
        f"(deployment={deployment})"
    )

    # Shape validation + local_runtime parsing are shared with /edit. See
    # registry/utils/local_runtime_validation.py.
    validate_deployment_shape(
        is_local=is_local,
        proxy_pass_url=proxy_pass_url,
        local_runtime=local_runtime,
    )
    local_runtime_obj = parse_and_validate_local_runtime(local_runtime) if is_local else None

    # Ensure path starts with a slash
    if not path.startswith("/"):
        path = "/" + path

    # Process tags
    tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()]

    # Local servers get supplementary tags pre-persist:
    # - unpinned-version: warning for missing version pin / image digest.
    # - security-pending-local: registry skips automated scan for stdio servers.
    if is_local and local_runtime_obj is not None:
        tag_list = add_unpinned_warning_tag(local_runtime_obj.model_dump(), tag_list)
        if "security-pending-local" not in tag_list:
            tag_list.append("security-pending-local")

    visibility, allowed_groups_list = _validate_visibility_and_groups(visibility, allowed_groups)

    # Resolve caller-supplied id (or auto-generate). No Pydantic model guards
    # this form route, so resolve_asset_id is the only id validation here —
    # map its InvalidAssetIdError to 422 explicitly. The feature-flag gate raises
    # CallerSuppliedIdDisabledError (a subclass), so it maps to 422 here too.
    try:
        check_caller_supplied_id_allowed(id, settings.allow_caller_supplied_asset_id)
        resolved_id = resolve_asset_id(id)
    except InvalidAssetIdError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid asset id: {e}",
        )
    if id is not None:
        logger.info(f"Honoring caller-supplied id for server '{name}'")
        ASSET_ID_SUPPLIED_TOTAL.labels(asset_type="server").inc()

    server_entry: dict[str, Any] = {
        "id": resolved_id,
        "server_name": name,
        "description": description,
        "path": path,
        "tags": tag_list,
        "num_tools": num_tools,
        "license": license_str,
        "tool_list": [],
        "visibility": visibility,
        "allowed_groups": allowed_groups_list,
        "deployment": deployment,
        "registered_by": user_context["username"],
        "metadata": {},
    }

    # Deployment-specific fields
    if is_local:
        server_entry["local_runtime"] = local_runtime_obj.model_dump()
    else:
        server_entry["proxy_pass_url"] = proxy_pass_url
        if mcp_endpoint:
            server_entry["mcp_endpoint"] = mcp_endpoint
        if sse_endpoint:
            server_entry["sse_endpoint"] = sse_endpoint

    # Per-server Connect-config overrides (token-less IDE OAuth login + /mcp path).
    # None = unset (auto-detect / fall back to the registry-wide default).
    if oauth_client_id is not None:
        server_entry["oauth_client_id"] = oauth_client_id
    if append_mcp_path is not None:
        server_entry["append_mcp_path"] = append_mcp_path

    # Add metadata if provided (expects JSON string)
    if metadata:
        try:
            import json

            parsed_metadata = parse_metadata_json(metadata)
            server_entry["metadata"] = _coerce_metadata_to_dict(parsed_metadata, path)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON in metadata field",
            )
        except MetadataLimitError as e:
            limit_error = _metadata_decode_violation(e, path)
        else:
            limit_error = _metadata_limit_violation(server_entry["metadata"], path)
        if limit_error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=limit_error,
            )

    # Registration gate check (admission control, issue #809)
    # Called BEFORE credential encryption so sanitize() can strip plaintext fields
    gate_result = await check_registration_gate(
        asset_type="server",
        operation="register",
        source_api="/servers/register",
        registration_payload=server_entry,
        raw_headers=request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(f"Registration gate denied server '{name}': {gate_result.error_message}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Record the registrant's account id beside registered_by. Added after the
    # gate so the payload the gate sees is unchanged.
    server_entry.update(owner_fields_for_create(user_context, entity_type="server", path=path))

    # Auth fields — local servers must use auth_scheme='none' (validated by ServerInfo).
    if is_local:
        server_entry["auth_scheme"] = "none"
    else:
        if auth_scheme and auth_scheme in VALID_AUTH_SCHEMES:
            server_entry["auth_scheme"] = auth_scheme
        if auth_header_name:
            server_entry["auth_header_name"] = auth_header_name
        if auth_credential and auth_scheme != "none":
            server_entry["auth_credential"] = auth_credential
            try:
                encrypt_credential_in_server_dict(server_entry)
            except Exception as e:
                logger.error(f"Failed to encrypt credential type={type(e).__name__}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to encrypt credential",
                )

    # Custom headers: validate and encrypt
    validated_custom_headers = _parse_and_validate_custom_headers(custom_headers)
    if validated_custom_headers:
        from ..utils.credential_encryption import encrypt_custom_headers_in_server_dict

        server_entry["custom_headers"] = validated_custom_headers
        try:
            encrypt_custom_headers_in_server_dict(server_entry)
        except Exception as e:
            logger.error(f"Failed to encrypt custom headers type={type(e).__name__}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to encrypt custom headers",
            )

    # Add lifecycle and federation fields. Apply the enforced-status policy
    # (Issue #1330): when REGISTRATION_ENFORCED_STATUS is set, a missing status
    # is forced to it and a mismatched status is rejected with 400.
    try:
        effective_status = enforce_registration_status(service_status, "server")
    except EnforcedStatusError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    if effective_status:
        server_entry["status"] = effective_status

    # Add provider information (stored as nested AgentProvider object).
    # A half-filled pair is rejected with a 400 naming the missing field.
    provider_entry = _build_provider_entry(provider_organization, provider_url)
    if provider_entry is not None:
        server_entry["provider"] = provider_entry

    # Add source timestamps
    if source_created_at:
        try:
            from datetime import datetime

            # Validate ISO format
            datetime.fromisoformat(source_created_at.replace("Z", "+00:00"))
            server_entry["source_created_at"] = source_created_at
        except ValueError:
            logger.warning(f"Invalid source_created_at format: {source_created_at}")

    if source_updated_at:
        try:
            from datetime import datetime

            datetime.fromisoformat(source_updated_at.replace("Z", "+00:00"))
            server_entry["source_updated_at"] = source_updated_at
        except ValueError:
            logger.warning(f"Invalid source_updated_at format: {source_updated_at}")

    # Register the server (or new version if path exists with different version)
    result = await server_service.register_server(server_entry, scan_on_registration=True)

    if not result["success"]:
        # Check if it's a version conflict (same path, same version)
        logger.warning(f"Server registration failed for path '{path}': {result['message']}")
        return JSONResponse(
            status_code=409,
            content={
                "error": "Service registration failed",
                "detail": "Check server logs for more information",
            },
        )

    # Handle new version registration vs new server
    if result.get("is_new_version"):
        logger.info(
            f"New version registered: '{name}' version '{server_entry.get('version')}' "
            f"at path '{path}' by user '{user_context['username']}'"
        )
        return JSONResponse(
            status_code=201,
            content={
                "message": f"Service '{name}' version registered successfully",
                "service": strip_credentials_from_dict(server_entry),
                "is_new_version": True,
                "existing_version": result.get("existing_version"),
            },
        )

    # New server - proceed with full setup
    # Index in DocumentDB search with current enabled state
    is_enabled = await server_service.is_service_enabled(path)
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.index_server(path, server_entry, is_enabled)
    except Exception as e:
        logger.warning(f"Failed to update search index for {path}: {e}")

    # Signal nginx config needs regeneration (debounced, not immediate)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(path)

    # Security scanning (non-blocking, non-fatal). Skipped for local stdio servers —
    # they're already tagged 'security-pending-local' before persist.
    if not is_local:
        asyncio.create_task(
            _perform_security_scan_on_registration(path, proxy_pass_url, server_entry)
        )

    # Registration webhook (Issue #742)
    asyncio.create_task(
        send_registration_webhook(
            event_type="registration",
            registration_type="server",
            card_data=strip_credentials_from_dict(server_entry),
            performed_by=user_context["username"],
        )
    )

    logger.info(
        f"New service registered: '{name}' at path '{path}' by user '{user_context['username']}'"
    )

    return JSONResponse(
        status_code=201,
        content={
            "message": "Service registered successfully",
            "service": strip_credentials_from_dict(server_entry),
        },
    )


@router.post(
    "/internal/register",
    responses={409: {"description": "Registration conflicts with the current server record."}},
)
async def internal_register_service(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    name: Annotated[str, Form()],
    description: Annotated[str, Form()],
    path: Annotated[str, Form()],
    proxy_pass_url: Annotated[str, Form()],
    tags: Annotated[str, Form()] = "",
    num_tools: Annotated[int, Form()] = 0,
    license_str: Annotated[str, Form(alias="license")] = "N/A",
    overwrite: Annotated[bool, Form()] = True,
    auth_provider: Annotated[str | None, Form()] = None,
    auth_scheme: Annotated[str, Form()] = "none",
    auth_credential: Annotated[str | None, Form()] = None,
    auth_header_name: Annotated[str | None, Form()] = None,
    custom_headers: Annotated[str | None, Form()] = None,
    supported_transports: Annotated[str | None, Form()] = None,
    headers: Annotated[str | None, Form()] = None,
    tool_list_json: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form()] = None,
    visibility: Annotated[str, Form()] = "public",
    allowed_groups: Annotated[str | None, Form()] = None,
):
    """Internal service registration endpoint for mcpgw-server (requires admin authentication)."""
    logger.debug("INTERNAL REGISTER: Function called - starting execution")

    from ..health.service import health_service

    logger.debug(
        f"INTERNAL REGISTER: Request parameters - name={name}, path={path}, "
        f"proxy_pass_url={redact_url(proxy_pass_url)}"
    )

    logger.info(f"Internal service registration request from caller '{caller}'")

    # Validate path format
    if not path.startswith("/"):
        path = "/" + path
    logger.debug(f"INTERNAL REGISTER: Validated path: {path}")

    # Process tags
    tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()] if tags else []
    logger.debug(f"INTERNAL REGISTER: Processed tags: {tag_list}")

    # Process supported_transports
    if supported_transports:
        try:
            transports_list = (
                json.loads(supported_transports)
                if supported_transports.startswith("[")
                else [t.strip() for t in supported_transports.split(",")]
            )
        except Exception as e:
            logger.warning(
                f"INTERNAL REGISTER: Failed to parse supported_transports, using default: {e}"
            )
            transports_list = ["streamable-http"]
    else:
        transports_list = ["streamable-http"]

    # Process headers
    headers_list = []
    if headers:
        try:
            headers_list = json.loads(headers) if isinstance(headers, str) else headers
        except Exception as e:
            logger.warning(
                f"INTERNAL REGISTER: Failed to parse headers type={type(e).__name__}",
            )

    # Process tool_list
    tool_list = []
    if tool_list_json:
        try:
            tool_list = (
                json.loads(tool_list_json) if isinstance(tool_list_json, str) else tool_list_json
            )
        except Exception as e:
            logger.warning(f"INTERNAL REGISTER: Failed to parse tool_list_json: {e}")

    # Process allowed_groups (comma-separated string to list)
    allowed_groups_list = []
    if allowed_groups:
        allowed_groups_list = [g.strip() for g in allowed_groups.split(",") if g.strip()]

    # Validate and normalize visibility value
    from ..utils.visibility import (
        VALID_VISIBILITY_VALUES,
        _normalize_visibility,
    )

    visibility = _normalize_visibility(visibility)
    if visibility not in VALID_VISIBILITY_VALUES:
        visibility = "public"  # Default to public for unrecognized values

    # Validate auth_scheme
    if auth_scheme not in VALID_AUTH_SCHEMES:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid auth_scheme",
                "reason": f"auth_scheme must be one of: {VALID_AUTH_SCHEMES}",
            },
        )

    # Create server entry with auto-generated UUID
    from uuid import uuid4

    server_entry: dict[str, Any] = {
        "id": str(uuid4()),
        "server_name": name,
        "description": description,
        "path": path,
        "proxy_pass_url": proxy_pass_url,
        "supported_transports": transports_list,
        "auth_scheme": auth_scheme,
        "tags": tag_list,
        "num_tools": num_tools,
        "license": license_str,
        "tool_list": tool_list,
        "visibility": visibility,
        "allowed_groups": allowed_groups_list,
        "metadata": {},
    }

    # Add optional fields if provided
    if auth_provider:
        server_entry["auth_provider"] = auth_provider
    if headers_list:
        server_entry["headers"] = headers_list
    if auth_header_name:
        server_entry["auth_header_name"] = auth_header_name
    if metadata:
        try:
            parsed_metadata = (
                parse_metadata_json(metadata) if isinstance(metadata, str) else metadata
            )
            server_entry["metadata"] = _coerce_metadata_to_dict(parsed_metadata, path)
        except json.JSONDecodeError:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid metadata", "reason": "metadata must be valid JSON"},
            )
        except MetadataLimitError as e:
            limit_error = _metadata_decode_violation(e, path)
        else:
            limit_error = _metadata_limit_violation(server_entry["metadata"], path)
        if limit_error:
            return JSONResponse(
                status_code=422,
                content={"error": "Invalid metadata", "reason": limit_error},
            )

    # Registration gate check (admission control, issue #809)
    gate_result = await check_registration_gate(
        asset_type="server",
        operation="register",
        source_api="/internal/register",
        registration_payload=server_entry,
        raw_headers=request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied internal server '{name}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Encrypt credential before storage (if provided)
    if auth_credential and auth_scheme != "none":
        server_entry["auth_credential"] = auth_credential
        try:
            encrypt_credential_in_server_dict(server_entry)
        except ValueError as e:
            logger.error(f"Credential encryption failed type={type(e).__name__}")
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Credential encryption failed. Please ensure SECRET_KEY is configured.",
                },
            )

    # Custom headers: validate and encrypt
    validated_custom_headers = _parse_and_validate_custom_headers(custom_headers)
    if validated_custom_headers:
        from ..utils.credential_encryption import encrypt_custom_headers_in_server_dict

        server_entry["custom_headers"] = validated_custom_headers
        try:
            encrypt_custom_headers_in_server_dict(server_entry)
        except Exception as e:
            logger.error(f"Failed to encrypt custom headers type={type(e).__name__}")
            return JSONResponse(
                status_code=500,
                content={"error": "Failed to encrypt custom headers"},
            )

    logger.debug(f"INTERNAL REGISTER: Created server entry for path: {path}")
    logger.debug(f"INTERNAL REGISTER: Overwrite parameter: {overwrite}")

    # Check if server exists and handle overwrite logic
    existing_server = await server_service.get_server_info(path)
    _refuse_openapi_managed(existing_server, "replace")
    if existing_server and not overwrite:
        logger.debug(f"INTERNAL REGISTER: Server exists and overwrite=False for path {path}")
        return JSONResponse(
            status_code=409,  # Conflict status code for existing resource
            content={
                "error": "Service registration failed",
                "reason": f"A service with path '{path}' already exists",
                "suggestion": "Set overwrite=true or use the remove command first",
            },
        )

    # Register the server (this will overwrite if server exists and overwrite=True)
    logger.debug("INTERNAL REGISTER: Calling server_service.register_server")
    if existing_server and overwrite:
        logger.debug(f"INTERNAL REGISTER: Overwriting existing server at path {path}")
        success = await server_service.update_server(path, server_entry, scan_on_registration=True)
        failure_reason = "Server overwrite failed"
        is_new_version = False
    else:
        # A record an internal service creates has no registrant name and no
        # account id, as before owner ids existed: no user's name or account
        # matches it, so only an admin can change it. The service's identity is
        # in the audit record, never in registered_by, where a user whose login
        # equals the service subject would match it.
        server_entry.update({OWNER_ID_FIELD: None, OWNER_PROVIDER_FIELD: None})
        result = await server_service.register_server(server_entry, scan_on_registration=True)
        success = result["success"]
        failure_reason = result.get("message", "unknown error")
        is_new_version = result.get("is_new_version", False)

    if not success:
        logger.warning(
            "INTERNAL REGISTER: Registration failed for path %s: %s", path, failure_reason
        )
        return JSONResponse(
            status_code=409,  # Conflict status code for existing resource
            content={
                "error": "Service registration failed",
                "detail": "Check server logs for more information",
            },
        )

    logger.debug("INTERNAL REGISTER: Auto-enabling newly registered server")

    # Automatically enable the newly registered server before search indexing
    try:
        toggle_success = await server_service.toggle_service(path, True)
        if toggle_success:
            logger.info(f"Successfully auto-enabled server {path} after registration")
        else:
            logger.warning(f"Failed to auto-enable server {path} after registration")
    except Exception as e:
        logger.error(f"Error auto-enabling server {path}: {e}")
        # Non-fatal error - server is registered but not enabled

    logger.debug("INTERNAL REGISTER: Server registered successfully, updating search index")

    # Index in DocumentDB search with current enabled state (should be True after auto-enable)
    is_enabled = await server_service.is_service_enabled(path)
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.index_server(path, server_entry, is_enabled)
    except Exception as e:
        logger.warning(f"Failed to update search index for {path}: {e}")

    # Signal nginx config needs regeneration (debounced, not immediate)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()

    logger.debug("INTERNAL REGISTER: Broadcasting health status update")

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(path)

    logger.debug("INTERNAL REGISTER: Updating scopes for new server")

    # Update scopes with the new server's tools
    from ..services.scope_service import update_server_scopes

    # Get the tool list from the server entry
    tool_names: list[str] = []
    raw_tool_list = server_entry.get("tool_list") if isinstance(server_entry, dict) else None
    if isinstance(raw_tool_list, list):
        tool_names = [
            tool["name"] for tool in raw_tool_list if isinstance(tool, dict) and "name" in tool
        ]

    # Update scopes and reload auth server
    try:
        await update_server_scopes(path, name, tool_names)
        logger.info(f"Successfully updated scopes for server {path} with {len(tool_names)} tools")
    except Exception as e:
        logger.error(f"Failed to update scopes for server {path}: {e}")
        # Non-fatal error - server is registered but scopes not updated

    # Security scanning if enabled (non-blocking — scan is non-fatal, don't block response)
    asyncio.create_task(
        _perform_security_scan_on_registration(path, proxy_pass_url, server_entry, headers_list)
    )

    logger.debug("INTERNAL REGISTER: Registration complete, returning success response")
    logger.info(
        f"New service registered via internal endpoint: '{name}' at path '{path}' by caller '{caller}'"
    )

    return JSONResponse(
        status_code=201,
        content={
            "message": "Service registered successfully",
            "service": strip_credentials_from_dict(server_entry),
        },
    )


@router.post("/clear-security-pending-local/{service_path:path}")
async def clear_security_pending_local(
    request: Request,
    service_path: str,
    user_context: Annotated[dict, Depends(enhanced_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Admin action: mark a local server as security-reviewed.

    Removes the `security-pending-local` tag from a local server. Local
    servers can't be auto-scanned (no HTTP endpoint), so the tag is added at
    registration and persists until an admin manually clears it. This
    endpoint provides a discoverable way to do that — the alternative is
    editing the tags string via the edit form.
    """
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clearing security-pending-local requires admin privileges",
        )

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Server not found")

    if server_info.get("deployment") != DeploymentType.LOCAL:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="security-pending-local only applies to local servers",
        )

    tags = list(server_info.get("tags", []))
    if "security-pending-local" not in tags:
        return {"message": "Tag not present; nothing to do", "tags": tags}

    tags = [t for t in tags if t != "security-pending-local"]
    updated_entry = {**server_info, "tags": tags}

    success = await server_service.update_server(service_path, updated_entry)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update server",
        )

    is_enabled = await server_service.is_service_enabled(service_path)
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.index_server(service_path, updated_entry, is_enabled)
    except Exception as e:
        logger.warning(f"Failed to update search index for {service_path}: {e}")

    logger.info(
        f"Cleared security-pending-local from '{service_path}' by user '{user_context['username']}'"
    )

    return {"message": "Tag cleared", "tags": tags}


@router.post("/internal/remove")
async def internal_remove_service(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    service_path: Annotated[str, Form()],
):
    """Internal service removal endpoint for mcpgw-server (requires admin authentication)."""
    from ..health.service import health_service

    logger.debug("INTERNAL REMOVE: Function called - starting execution")

    logger.info(
        f"Internal service removal request from caller '{caller}' for service '{service_path}'"
    )

    # Validate path format
    if not service_path.startswith("/"):
        service_path = "/" + service_path

    logger.debug(f"INTERNAL REMOVE: Normalized service path: {service_path}")

    # Check if server exists
    server_info = await server_service.get_server_info(service_path)
    _refuse_openapi_managed(server_info, "remove")
    if not server_info:
        logger.debug(f"INTERNAL REMOVE: Service not found at path '{service_path}'")
        return JSONResponse(
            status_code=404,
            content={
                "error": "Service not found",
                "reason": f"No service registered at path '{service_path}'",
                "suggestion": "Check the service path and ensure it is registered",
            },
        )

    logger.debug("INTERNAL REMOVE: Service found, proceeding with removal")

    # Remove the server
    success = await server_service.remove_server(service_path)

    if not success:
        logger.debug(f"INTERNAL REMOVE: Failed to remove service at path '{service_path}'")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Service removal failed",
                "reason": f"Failed to remove service at path '{service_path}'",
                "suggestion": "Check server logs for detailed error information",
            },
        )

    logger.debug("INTERNAL REMOVE: Service removed successfully, updating search index")

    # Remove from DocumentDB search index
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.remove_entity(service_path)
    except Exception as e:
        logger.warning(f"Failed to remove search index for {service_path}: {e}")

    logger.debug("INTERNAL REMOVE: Regenerating Nginx configuration")

    # Flush nginx config immediately (delete must take effect before response)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()
    await nginx_reload_scheduler.flush_now()

    logger.debug("INTERNAL REMOVE: Broadcasting health status update")

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(service_path)

    logger.debug("INTERNAL REMOVE: Removing server from scopes")

    # Remove server from scopes and reload auth server
    from ..services.scope_service import remove_server_scopes

    try:
        await remove_server_scopes(service_path)
        logger.info(f"Successfully removed server {service_path} from scopes")
    except Exception as e:
        logger.error(f"Failed to remove server {service_path} from scopes: {e}")
        # Non-fatal error - server is removed but scopes not updated

    logger.debug("INTERNAL REMOVE: Removal complete, returning success response")
    logger.info(f"Service removed via internal endpoint: '{service_path}' by caller '{caller}'")

    return JSONResponse(
        status_code=200,
        content={
            "message": "Service removed successfully",
            "service_path": service_path,
        },
    )


@router.post("/internal/toggle")
async def internal_toggle_service(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    service_path: Annotated[str, Form()],
):
    """Internal service toggle endpoint for mcpgw-server (requires admin authentication)."""
    from ..health.service import health_service

    logger.debug("INTERNAL TOGGLE: Function called - starting execution")

    # Ensure service_path starts with /
    if not service_path.startswith("/"):
        service_path = "/" + service_path

    # Check if server exists
    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        logger.debug(f"INTERNAL TOGGLE: Service not found at path '{service_path}'")
        return JSONResponse(
            status_code=404,
            content={
                "error": "Service not found",
                "reason": f"No service registered at path '{service_path}'",
                "suggestion": "Check the service path and ensure it is registered",
            },
        )

    logger.debug("INTERNAL TOGGLE: Service found, proceeding with toggle")

    # Get current state and toggle it
    current_state = await server_service.is_service_enabled(service_path)
    new_state = not current_state
    success = await server_service.toggle_service(service_path, new_state)

    if not success:
        logger.debug(f"INTERNAL TOGGLE: Failed to toggle service at path '{service_path}'")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Service toggle failed",
                "reason": f"Failed to toggle service at path '{service_path}'",
                "suggestion": "Check server logs for detailed error information",
            },
        )

    server_name = server_info["server_name"]
    logger.info(f"Toggled '{server_name}' ({service_path}) to {new_state} by caller '{caller}'")

    # If enabling, perform immediate health check
    status_result = "disabled"
    last_checked_iso = None
    if new_state:
        logger.info(f"Performing immediate health check for {service_path} upon toggle ON...")
        try:
            (
                status_result,
                last_checked_dt,
            ) = await health_service.perform_immediate_health_check(service_path)
            last_checked_iso = last_checked_dt.isoformat() if last_checked_dt else None
            logger.info(
                f"Immediate health check for {service_path} completed. Status: {status_result}"
            )
        except Exception as e:
            logger.error(f"ERROR during immediate health check for {service_path}: {e}")
            status_result = f"error: immediate check failed ({type(e).__name__})"
    else:
        # When disabling, set status to disabled
        status_result = "disabled"
        logger.info(f"Service {service_path} toggled OFF. Status set to disabled.")

    # Update DocumentDB search index with new enabled state
    from ..repositories.factory import get_search_repository

    search_repo = get_search_repository()
    await search_repo.index_server(service_path, server_info, new_state)

    # Flush nginx config immediately (toggle must take effect before response)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()
    await nginx_reload_scheduler.flush_now()

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(service_path)

    logger.debug("INTERNAL TOGGLE: Toggle complete, returning success response")
    return JSONResponse(
        status_code=200,
        content={
            "message": "Service toggled successfully",
            "service_path": service_path,
            "new_enabled_state": new_state,
            "status": status_result,
            "last_checked_iso": last_checked_iso,
            "num_tools": server_info.get("num_tools", 0),
        },
    )


@router.post("/internal/healthcheck")
async def internal_healthcheck(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
):
    """Internal health check endpoint for mcpgw-server (requires admin authentication).

    Unfiltered: it authenticates a service with validate_internal_auth, not a
    user, so there is no user grant to filter by.
    """
    from ..health.service import health_service

    logger.debug("INTERNAL HEALTHCHECK: Function called - starting execution")

    logger.info(f"Internal healthcheck request from caller '{caller}'")

    # Get health status for all servers
    try:
        health_data = await health_service.get_all_health_status()
        logger.info(f"Retrieved health status for {len(health_data)} servers")

        return JSONResponse(status_code=200, content=health_data)

    except Exception as e:
        logger.exception("Failed to retrieve health status")
        raise HTTPException(status_code=500, detail="Failed to retrieve health status")


@router.get("/edit/{service_path:path}", response_class=HTMLResponse)
async def edit_server_form(
    request: Request,
    service_path: str,
    user_context: Annotated[dict, Depends(enhanced_auth)],
):
    """Show edit form for a service (requires modify_service UI permission)."""

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not found")

    service_name = server_info["server_name"]

    # Check if user has modify_service permission for this specific service
    if not user_has_asset_permission("server", "modify", service_name, user_context):
        logger.warning(
            f"User {user_context['username']} attempted to access edit form for {service_name} without modify_service permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to modify {service_name}",
        )

    # For non-admin users, check if they have access to this specific server
    if not user_context["is_admin"]:
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            logger.warning(
                f"User {user_context['username']} attempted to edit service {service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to edit this server",
            )

    _require_server_owner_or_admin(server_info, user_context, "edit")

    return templates.TemplateResponse(
        request,
        "edit_server.html",
        {
            "server": server_info,
            "username": user_context["username"],
            "user_context": user_context,
            "csrf_token": (
                generate_csrf_token(user_context["session_id"])
                if user_context.get("session_id")
                else ""
            ),
        },
    )


@router.post("/edit/{service_path:path}")
async def edit_server_submit(
    request: Request,
    service_path: str,
    name: Annotated[str, Form()],
    user_context: Annotated[dict, Depends(enhanced_auth)],
    proxy_pass_url: Annotated[str | None, Form()] = None,
    description: Annotated[str, Form()] = "",
    tags: Annotated[str, Form()] = "",
    num_tools: Annotated[int, Form()] = 0,
    license_str: Annotated[str, Form(alias="license")] = "N/A",
    mcp_endpoint: Annotated[str | None, Form()] = None,
    sse_endpoint: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form()] = None,
    visibility: Annotated[str | None, Form()] = None,
    allowed_groups: Annotated[str | None, Form()] = None,
    service_status: Annotated[str | None, Form(alias="status")] = None,
    auth_scheme: Annotated[str, Form()] = "none",
    auth_credential: Annotated[str | None, Form()] = None,
    auth_header_name: Annotated[str | None, Form()] = None,
    deployment: Annotated[str | None, Form()] = None,
    local_runtime: Annotated[str | None, Form()] = None,
    custom_headers: Annotated[str | None, Form()] = None,
    oauth_client_id: Annotated[str | None, Form()] = None,
    append_mcp_path: Annotated[bool | None, Form()] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Handle server edit form submission (requires modify_service UI permission).

    Local servers (deployment='local') are edited the same way: pass
    `deployment=local` and `local_runtime` as a JSON-encoded string. Local edits
    require admin privileges, mirroring the registration gate. If `deployment`
    is omitted, the existing server's deployment is preserved.
    """
    from ..utils.local_runtime_validation import (
        add_unpinned_warning_tag,
        parse_and_validate_local_runtime,
        validate_deployment_shape,
    )

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    # Check if the server exists and get service name
    server_info = await server_service.get_server_info(service_path)
    _refuse_openapi_managed(server_info, "edit")
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not found")
    _refuse_federated_server(server_info, user_context, service_path)

    service_name = server_info["server_name"]

    # Validate deployment value if provided.
    if deployment is not None and deployment not in ("remote", "local"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="deployment must be 'remote' or 'local'",
        )

    # Resolve effective deployment: explicit field wins, else preserve existing.
    existing_deployment = server_info.get("deployment", "remote")
    effective_deployment = deployment or existing_deployment
    is_local = effective_deployment == DeploymentType.LOCAL

    # Reject deployment-type changes on edit. Switching remote↔local is a
    # fundamental shape change (proxy_pass_url ↔ local_runtime, transport,
    # auth, nginx route lifecycle, audit-trail provenance). Force re-register.
    if deployment is not None and deployment != existing_deployment:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Cannot change deployment from '{existing_deployment}' to "
                f"'{deployment}' on edit. Delete and re-register the server."
            ),
        )

    # Permission check
    if is_local:
        # Local edits distribute executable launch recipes — admin-only.
        if not user_context.get("is_admin"):
            logger.warning(
                f"User {user_context['username']} attempted to edit local server "
                f"{service_path} without admin privileges"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Editing local servers requires admin privileges",
            )
    else:
        # Remote edit — standard modify_service permission check.
        if not user_has_asset_permission("server", "modify", service_name, user_context):
            logger.warning(
                f"User {user_context['username']} attempted to edit service "
                f"{service_name} without modify_service permission"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You do not have permission to modify {service_name}",
            )

        # For non-admin users, also check per-server access.
        if not user_context["is_admin"]:
            if not await server_service.user_can_access_server_path(
                service_path, user_context["accessible_servers"]
            ):
                logger.warning(
                    f"User {user_context['username']} attempted to edit service "
                    f"{service_path} without access"
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have access to edit this server",
                )

        # Scope alone is not enough: docs/scopes-mgmt.md requires scope AND
        # ownership for a non-admin, as PUT and PATCH /servers/{path} enforce.
        _require_server_owner_or_admin(server_info, user_context, "edit")

        # A non-admin in with-gateway mode never sees the backend URL
        # (GET /server_details redacts it), so the edit modal posts it blank.
        # Blank means "keep the stored URL", never a change and never an error.
        if not (proxy_pass_url or "").strip():
            proxy_pass_url = server_info.get("proxy_pass_url")

    # Shape validation + local_runtime parsing are shared with /register.
    validate_deployment_shape(
        is_local=is_local,
        proxy_pass_url=proxy_pass_url,
        local_runtime=local_runtime,
    )
    local_runtime_obj = parse_and_validate_local_runtime(local_runtime) if is_local else None

    # Process tags
    tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()]

    # Maintain local-server tags on edit. Re-evaluate unpinned-version against
    # the new runtime. Reset the security review (re-add security-pending-local)
    # whenever the launch recipe content has materially changed — the admin's
    # prior approval was for the OLD recipe. If the recipe is unchanged
    # (e.g. cosmetic edits to description/tags/status), preserve the previous
    # review state.
    if is_local and local_runtime_obj is not None:
        # Drop the stale unpinned-version tag; it will be re-added if still
        # applicable to the new runtime.
        tag_list = [t for t in tag_list if t != "unpinned-version"]
        tag_list = add_unpinned_warning_tag(local_runtime_obj.model_dump(), tag_list)

        existing_tags = list(server_info.get("tags", []) or [])
        # Round-trip the existing recipe through LocalRuntime so the comparison
        # is field-for-field with the new one (defaults filled in identically,
        # field order normalized). Fall back to "changed" if the stored shape
        # is malformed — safer to force a re-review than to skip one.
        from ..core.schemas import LocalRuntime  # local import: avoids cycles

        existing_raw = server_info.get("local_runtime") or {}
        try:
            existing_normalized = LocalRuntime.model_validate(existing_raw).model_dump()
        except Exception:
            existing_normalized = None
        new_runtime = local_runtime_obj.model_dump()
        recipe_changed = existing_normalized != new_runtime

        if recipe_changed:
            # Force a fresh manual review — clear any previous "reviewed" state.
            if "security-pending-local" not in tag_list:
                tag_list.append("security-pending-local")
            logger.info(
                f"Local-runtime recipe for {service_path} changed on edit; "
                "re-adding security-pending-local for fresh admin review."
            )
        else:
            # Recipe unchanged — preserve whatever review state existed before.
            if (
                "security-pending-local" in existing_tags
                and "security-pending-local" not in tag_list
            ):
                tag_list.append("security-pending-local")

    # The web UI's edit form has no visibility control and never sends one. The
    # old "public" default turned every UI save into a visibility change, so an
    # omitted visibility now keeps the stored value and its groups.
    if visibility is None:
        visibility = server_info.get("visibility") or "public"
        if allowed_groups is None:
            allowed_groups = ",".join(server_info.get("allowed_groups") or [])
    visibility, allowed_groups_list = _validate_visibility_and_groups(visibility, allowed_groups)

    # Prepare updated server data
    updated_server_entry: dict[str, Any] = {
        "server_name": name,
        "description": description,
        "path": service_path,
        "tags": tag_list,
        "num_tools": num_tools,
        "license": license_str,
        "tool_list": server_info.get("tool_list", []),
        "visibility": visibility,
        "allowed_groups": allowed_groups_list,
        "deployment": effective_deployment,
        # Preserve audit trail; edits don't reset it.
        "registered_by": server_info.get("registered_by"),
    }

    # Deployment-specific fields
    if is_local:
        updated_server_entry["local_runtime"] = local_runtime_obj.model_dump()
    else:
        updated_server_entry["proxy_pass_url"] = proxy_pass_url
        if mcp_endpoint:
            updated_server_entry["mcp_endpoint"] = mcp_endpoint
        if sse_endpoint:
            updated_server_entry["sse_endpoint"] = sse_endpoint

    # Per-server Connect-config overrides (token-less IDE OAuth login + /mcp path).
    # None = unset (auto-detect / fall back to the registry-wide default).
    if oauth_client_id is not None:
        updated_server_entry["oauth_client_id"] = oauth_client_id
    if append_mcp_path is not None:
        updated_server_entry["append_mcp_path"] = append_mcp_path

    # Add optional status if provided
    if service_status:
        updated_server_entry["status"] = service_status

    # Parse and add metadata if provided
    if metadata:
        try:
            import json

            updated_server_entry["metadata"] = parse_metadata_json(metadata)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON in metadata field",
            )
        except MetadataLimitError as e:
            limit_error = _metadata_decode_violation(e, service_path)
        else:
            limit_error = _metadata_limit_violation(
                updated_server_entry["metadata"],
                service_path,
            )
        if limit_error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=limit_error,
            )

    # Registration gate check (admission control, issue #809)
    gate_result = await check_registration_gate(
        asset_type="server",
        operation="update",
        source_api=f"/edit/{service_path}",
        registration_payload=updated_server_entry,
        raw_headers=request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied server update '{name}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Handle auth fields for edit. Local servers must use auth_scheme='none'
    # (validated by ServerInfo); we forcibly clear any submitted auth fields.
    # Fields that must be genuinely REMOVED, not merely absent from the dict:
    # update_server issues {"$set": doc}, a partial merge, so popping a key leaves the
    # stored value intact. Collected here and $unset after the write -- otherwise
    # "switch to none to revoke" leaves the ciphertext live, and switching back to
    # bearer later with a blank credential field silently reactivates it.
    credential_fields_to_unset: list[str] = []
    if is_local:
        updated_server_entry["auth_scheme"] = "none"
        credential_fields_to_unset += ["auth_credential_encrypted", "auth_header_name"]
        updated_server_entry.pop("auth_credential_encrypted", None)
        updated_server_entry.pop("auth_header_name", None)
    elif auth_scheme and auth_scheme in VALID_AUTH_SCHEMES:
        # Changing the scheme here clears credential config: it nulls backend_oauth
        # for every non-oauth scheme and clears the static credential for 'none'. The
        # owner-or-admin check above covers it, like every other field of this form.
        updated_server_entry["auth_scheme"] = auth_scheme
        # 'oauth' config (backend_oauth) is owned by PUT /servers/{path}/oauth-config;
        # the edit form never carries it, and the $set merge preserves the stored
        # config. For every non-oauth scheme, null it so a stale config can't be
        # silently re-activated by switching back to 'oauth' later.
        if auth_scheme != "oauth":
            updated_server_entry["backend_oauth"] = None
        if auth_header_name:
            updated_server_entry["auth_header_name"] = auth_header_name
        if auth_credential and auth_scheme != "none":
            updated_server_entry["auth_credential"] = auth_credential
            try:
                encrypt_credential_in_server_dict(updated_server_entry)
            except Exception as e:
                logger.error(f"Failed to encrypt credential type={type(e).__name__}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to encrypt credential",
                )
        elif auth_scheme == "none":
            # Clear credentials when switching to no auth (see the $unset note above)
            credential_fields_to_unset += ["auth_credential_encrypted", "auth_header_name"]
            updated_server_entry.pop("auth_credential_encrypted", None)
            updated_server_entry.pop("auth_header_name", None)

    # Custom headers: partial-update merge with stored values
    validated_custom = _parse_and_validate_custom_headers(custom_headers, allow_empty_values=True)
    if validated_custom is not None:
        from datetime import UTC, datetime

        from ..utils.credential_encryption import (
            decrypt_credential,
            encrypt_custom_headers_in_server_dict,
        )

        if validated_custom == []:
            updated_server_entry["custom_headers_encrypted"] = []
            updated_server_entry["custom_header_names"] = []
            updated_server_entry["custom_headers_updated_at"] = datetime.now(UTC).isoformat()
        else:
            # Re-fetch with credentials to access encrypted header values
            server_info_with_creds = await server_service.get_server_info(
                service_path, include_credentials=True
            )
            existing_by_name: dict[str, dict] = {
                entry["name"]: entry
                for entry in ((server_info_with_creds or {}).get("custom_headers_encrypted") or [])
            }
            merged_plaintext: list[dict] = []
            for entry in validated_custom:
                name = entry["name"]
                submitted_value = entry["value"]
                if submitted_value == "":
                    prior = existing_by_name.get(name)
                    if prior is None:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=(
                                f"Header '{name}' has no existing value to preserve; "
                                f"provide a non-empty value or remove the row."
                            ),
                        )
                    plaintext = decrypt_credential(prior["value_encrypted"])
                    if plaintext is None:
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=f"Could not preserve existing value for header '{name}'.",
                        )
                    merged_plaintext.append({"name": name, "value": plaintext})
                else:
                    merged_plaintext.append({"name": name, "value": submitted_value})

            updated_server_entry["custom_headers"] = merged_plaintext
            try:
                encrypt_custom_headers_in_server_dict(updated_server_entry)
            except Exception as e:
                logger.error(
                    f"Failed to encrypt custom headers on edit type={type(e).__name__}",
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to encrypt custom headers",
                )

    # Compute before the write: afterwards the stored credential is already gone.
    credentials_cleared = await _edit_clears_stored_credentials(
        service_path,
        updated_server_entry,
    )

    # Update server
    url_changed = not is_local and server_info.get("proxy_pass_url") != proxy_pass_url
    success = await server_service.update_server(
        service_path, updated_server_entry, scan_on_registration=not is_local
    )

    if not success:
        raise HTTPException(status_code=500, detail="Failed to save updated server data")

    # $unset what the merge above could only omit (see credential_fields_to_unset).
    if credential_fields_to_unset:
        await server_service.remove_server_fields(service_path, credential_fields_to_unset)

    if url_changed or updated_server_entry.get("security_scan_pending"):
        asyncio.create_task(
            _perform_security_scan_on_registration(
                service_path, proxy_pass_url, updated_server_entry
            )
        )

    # Update DocumentDB search embeddings
    is_enabled = await server_service.is_service_enabled(service_path)
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.index_server(service_path, updated_server_entry, is_enabled)
    except Exception as e:
        logger.warning(f"Failed to update search index for '{service_path}': {e}")

    # Flush nginx config immediately (edit must take effect before response)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()
    await nginx_reload_scheduler.flush_now()

    logger.info(f"Server '{name}' ({service_path}) updated by user '{user_context['username']}'")

    # Return JSON for API clients (React SPA), redirect for browser form submissions
    accept = request.headers.get("accept", "")
    if "application/json" in accept:
        response: dict[str, Any] = {
            "status": "ok",
            "message": f"Server '{name}' updated successfully",
        }
        if credentials_cleared:
            # The backend URL changed, so update_server dropped the stored
            # credential, custom headers, backend OAuth config and OBO egress.
            response["credentials_cleared"] = True
        return response

    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/tokens", response_class=HTMLResponse)
async def token_generation_page(
    request: Request, user_context: Annotated[dict, Depends(enhanced_auth)]
):
    """Show token generation page for authenticated users."""
    return templates.TemplateResponse(
        request,
        "token_generation.html",
        {
            "username": user_context["username"],
            "user_context": user_context,
            "user_scopes": user_context["scopes"],
            "available_scopes": user_context["scopes"],  # For the UI to show what's available
        },
    )


@router.get("/server_details/{service_path:path}")
async def get_server_details(
    request: Request,
    service_path: str,
    user_context: Annotated[dict, Depends(enhanced_auth)],
    metadata_fields: list[str] | None = Query(
        None,
        description=(
            "Comma-separated metadata field paths to include (dot-notation for nested). "
            "Example: 'owner,config.region'. Omit to return full metadata."
        ),
    ),
):
    """Get server details by path, or all servers if path is 'all' (filtered by permissions).

    A server with `security_scan_pending` set to true is waiting for its
    registration scan before the gateway can route traffic to it.
    """
    # Normalize the path to ensure it starts with '/'
    if not service_path.startswith("/"):
        service_path = "/" + service_path

    # Set audit action for server read
    if service_path == "/all":
        set_audit_action(request, "list", "server", description="List all server details")
    else:
        set_audit_action(
            request,
            "read",
            "server",
            resource_id=service_path,
            description=f"Read server details for {service_path}",
        )

    # Special case: if path is 'all' or '/all', return details for all accessible servers
    if service_path == "/all":
        if user_context["is_admin"]:
            return await server_service.get_all_servers()
        # A view_all holder (issue #2099) reads every server, with the same
        # non-admin redaction below as anyone else.
        if can_view_all(user_context):
            all_accessible = await server_service.get_all_servers()
        else:
            all_accessible = await server_service.get_all_servers_with_permissions(
                user_context["accessible_servers"]
            )
        # Strip internal backend URLs per server for non-admins in with-gateway
        # mode (this branch is non-admin only; admins returned above).
        if should_redact_backend_urls(user_context):
            for server_entry in all_accessible.values():
                if isinstance(server_entry, dict):
                    redact_server_backend_fields(server_entry)
        # The registry's own backend-auth credential config is owner-or-admin on its
        # dedicated GETs. This branch is non-admin only, and it returns EVERY server
        # the caller can reach in one response -- strictly more exposure than the
        # single-server path below -- so it needs the same projection. Per-server,
        # because ownership differs per record.
        for server_entry in all_accessible.values():
            if isinstance(server_entry, dict):
                redact_oauth_config_for_non_owner(server_entry, user_context)
        return all_accessible

    # Regular case: return details for a specific server
    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    # For non-admin users, check if they have access to this specific server
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            logger.warning(
                f"User {user_context['username']} attempted to access server details for {service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Redaction decision is per-request; compute once so both the local
    # early-return and the multi-version return path apply it.
    redact_backend = should_redact_backend_urls(user_context)

    # The registry's OWN backend-auth credentials config (token_url, client_id, the
    # custom authorize/token endpoints, the designated principal's OIDC sub) is
    # owner-or-admin on its dedicated GET endpoints. Access to the server is a weaker
    # check than ownership, so drop those blocks here for everyone else rather than
    # letting this endpoint bypass those guards. Applied once, before either return.
    redact_oauth_config_for_non_owner(server_info, user_context)

    # Prune the tool_list to what this caller may see, matching the list
    # endpoint (GET /servers) and the tool catalog. A caller with server
    # access but a restricted tool set must not see tool names outside that
    # set. filter_tools_for_user fails closed and passes through admin/wildcard.
    await _apply_tool_visibility(server_info, service_path, user_context, endpoint="server_details")

    # Apply metadata projection if requested (Issue #1277)
    _metadata_paths = parse_and_validate_metadata_fields(metadata_fields)
    if _metadata_paths is not None:
        server_info["metadata"] = project_metadata(server_info.get("metadata"), _metadata_paths)

    # Local (stdio) servers don't support multi-version routing — early-return
    # avoids guarding the synthesis block below. _build_versions_list() also
    # handles this (returns []), but skipping it here saves the work.
    if server_info.get("deployment") == DeploymentType.LOCAL:
        if redact_backend:
            redact_server_backend_fields(server_info)
        return server_info

    current_version = server_info.get("version", "v1.0.0")
    current_status = server_info.get("status", "stable")
    versions = await _build_versions_list(server_info, current_version, current_status)

    # Add versions to response if there are multiple versions
    if len(versions) > 1 or server_info.get("version_group"):
        server_info["versions"] = versions
        server_info["default_version"] = current_version

    # Strip internal backend URLs (top-level and per-version) for non-admins in
    # with-gateway mode, matching GET /servers/{path} and the versions endpoint.
    if redact_backend:
        redact_server_backend_fields(server_info)

    return server_info


@router.get("/servers/{path:path}/server.json")
async def get_server_canonical(
    request: Request,
    path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Return a server projected into the canonical MCP Registry server.json shape.

    Read-only export. Storage stays bespoke; this endpoint projects the stored
    document into a doc conforming to the upstream server.schema.json (see
    issue #1187). Auth mirrors the bespoke server read: same access check, and
    in with-gateway mode the backend URLs are redacted for non-admin callers.
    """
    service_path = _normalize_server_path(path)

    set_audit_action(
        request,
        "read",
        "server",
        resource_id=service_path,
        description=f"Read canonical server.json for {service_path}",
    )

    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    is_admin = user_context.get("is_admin", False)

    # Non-admin callers may only export servers they can access.
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        if not await server_service.user_can_access_server_path(
            service_path, user_context.get("accessible_servers", [])
        ):
            logger.warning(
                f"User {user_context.get('username')} attempted canonical export of "
                f"{service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Prune the tool_list to what this caller may see before projecting to the
    # canonical shape, so the _meta block cannot disclose tool names outside the
    # caller's allowlist. Matches GET /servers/{path}, get_server_details, and
    # the tool catalog. filter_tools_for_user fails closed (empty allowlist ->
    # no tools) and passes through admin / wildcard callers; it mutates the
    # fresh per-request server_info in place and keeps num_tools consistent, so
    # both fields are carried redacted into to_canonical's INTERNAL_FIELDS _meta.
    await _apply_tool_visibility(
        server_info,
        service_path,
        user_context,
        endpoint="server_canonical",
        blocked_mode="hide",
    )

    canonical, truncated = to_canonical(server_info)

    # In with-gateway mode non-admin clients reach servers through the gateway,
    # so the raw backend URL must not leak. Walk every _meta namespace plus the
    # top-level remotes block to strip proxy_pass_url and remotes[].url. Mirrors
    # the proxy_pass_url stripping in GET /api/servers/{path}: strip unless
    # registry-only, where users need the URL to connect directly.
    if not is_admin and settings.deployment_mode != DeploymentMode.REGISTRY_ONLY:
        canonical = redact_backend_urls(canonical)

    headers = {"X-Description-Truncated": "true"} if truncated else None
    return JSONResponse(content=canonical, headers=headers)


@router.get("/tools/{service_path:path}")
async def get_service_tools(
    service_path: str, user_context: Annotated[dict, Depends(enhanced_auth)]
):
    """Get tool list for a service (filtered by permissions)."""
    from ..core.mcp_client import mcp_client_service

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    # Handle special case for '/all' to return tools from all accessible servers
    if service_path == "/all":
        all_tools = []
        all_servers_tools = {}

        # Get servers based on user permissions
        # Admins and view_all holders (issue #2099) read every server's STORED
        # tool list here; this branch never fetches live.
        if can_skip_read_visibility(user_context):
            all_servers = await server_service.get_all_servers()
        else:
            all_servers = await server_service.get_all_servers_with_permissions(
                user_context["accessible_servers"]
            )

        for path, server_info in all_servers.items():
            # For '/all', we can use cached data to avoid too many MCP calls
            tool_list = server_info.get("tool_list")

            if tool_list is None or not isinstance(tool_list, list):
                continue

            server_name = server_info.get("server_name", "Unknown")
            # Issue #1026: prune per-server before aggregation. Skip
            # servers where the user has zero visible tools.
            filtered_list = await annotate_blocked_tools(
                path,
                filter_tools_for_user(
                    server_name,
                    tool_list,
                    user_context,
                    endpoint="tools_all",
                    server_path=path,
                ),
            )
            if not filtered_list:
                continue

            # Add server information to each tool
            server_tools = []
            for tool in filtered_list:
                # Create a copy of the tool with server info added
                tool_with_server = dict(tool)
                tool_with_server["server_path"] = path
                tool_with_server["server_name"] = server_name
                server_tools.append(tool_with_server)

            all_tools.extend(server_tools)
            all_servers_tools[path] = server_tools

        return {"service_path": "all", "tools": all_tools, "servers": all_servers_tools}

    # Handle specific server case - fetch live tools from MCP server
    # include_credentials so an authed upstream (bearer/api_key/oauth) gets its
    # credential on the live fetch; server_info is never serialized to the client.
    server_info = await server_service.get_server_info(service_path, include_credentials=True)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    # For non-admin users, check if they have access to this specific server.
    # A view_all holder (issue #2099) without that access gets the STORED tool
    # list only: the live fetch below sends the server's stored credential to the
    # backend and rewrites the stored list, which view_all must not trigger.
    if not user_context.get("is_admin"):
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            if can_view_all(user_context):
                stored_tools = await annotate_blocked_tools(
                    service_path,
                    filter_tools_for_user(
                        server_info.get("server_name", ""),
                        server_info.get("tool_list") or [],
                        user_context,
                        endpoint="tools_service",
                        server_path=service_path,
                    ),
                )
                return {"service_path": service_path, "tools": stored_tools, "cached": True}
            logger.warning(
                f"User {user_context['username']} attempted to access tools for {service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Check if service is enabled and healthy
    is_enabled = await server_service.is_service_enabled(service_path)
    if not is_enabled:
        raise HTTPException(status_code=400, detail="Cannot fetch tools from disabled service")

    proxy_pass_url = server_info.get("proxy_pass_url")
    if not proxy_pass_url:
        raise HTTPException(status_code=500, detail="Service has no proxy URL configured")

    logger.info(f"Fetching live tools for {service_path} from {redact_url(proxy_pass_url)}")

    try:
        # Call MCP client to fetch fresh tools using server configuration
        tool_list = await mcp_client_service.get_tools_from_server_with_server_info(
            proxy_pass_url, server_info
        )

        if tool_list is None:
            # If live fetch fails but we have cached tools, use those
            cached_tools = server_info.get("tool_list")
            if cached_tools is not None and isinstance(cached_tools, list):
                logger.warning(f"Failed to fetch live tools for {service_path}, using cached tools")
                # Issue #1026: filter cached fallback path
                cached_filtered = await annotate_blocked_tools(
                    service_path,
                    filter_tools_for_user(
                        server_info.get("server_name", ""),
                        cached_tools,
                        user_context,
                        endpoint="tools_service",
                        server_path=service_path,
                    ),
                )
                return {
                    "service_path": service_path,
                    "tools": cached_filtered,
                    "cached": True,
                }
            raise HTTPException(
                status_code=503,
                detail="Failed to fetch tools from MCP server. Service may be unhealthy.",
            )

        # Compare the same client-visible projection as background discovery,
        # including MCP Apps metadata.
        new_tool_count = len(tool_list)
        new_hash = tool_list_hash(tool_list)

        if tool_list_hash(server_info.get("tool_list")) != new_hash:
            revision = server_info.get("updated_at")
            if not revision:
                raise HTTPException(status_code=409, detail="Server revision unavailable")
            logger.info(f"Updating tool list for {service_path}. New count: {new_tool_count}")

            # A concurrent credential, endpoint or tool-block edit must survive
            # this live fetch. ServerService derives the page count and indexes
            # a fresh read after this field-scoped write.
            updated_server_info = {
                "tool_list": tool_list,
                "num_tools": new_tool_count,
                "tool_list_hash": new_hash,
            }
            if server_info.get("tool_list"):
                updated_server_info["tool_list_changed_at"] = datetime.now(UTC).isoformat()

            success = await server_service.update_server(
                service_path,
                updated_server_info,
                updated_fields=list(updated_server_info),
                expected_updated_at=revision,
            )
            if success:
                logger.info(f"Successfully updated tool list for {service_path}")
            else:
                raise HTTPException(
                    status_code=409, detail="Tool refresh could not be saved; refresh again"
                )

        # Issue #1026: filter live tools before returning
        filtered_tools = await annotate_blocked_tools(
            service_path,
            filter_tools_for_user(
                server_info.get("server_name", ""),
                tool_list,
                user_context,
                endpoint="tools_service",
                server_path=service_path,
            ),
        )
        return {"service_path": service_path, "tools": filtered_tools, "cached": False}

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"Error fetching tools for {service_path}: {e}")
        # Try to return cached tools if available
        cached_tools = server_info.get("tool_list")
        if cached_tools is not None and isinstance(cached_tools, list):
            logger.warning(
                f"Error fetching live tools for {service_path}, falling back to cached tools: {e}"
            )
            # Issue #1026: filter cached fallback path
            cached_filtered = await annotate_blocked_tools(
                service_path,
                filter_tools_for_user(
                    server_info.get("server_name", ""),
                    cached_tools,
                    user_context,
                    endpoint="tools_service",
                    server_path=service_path,
                ),
            )
            return {"service_path": service_path, "tools": cached_filtered, "cached": True}
        raise HTTPException(status_code=500, detail="Error fetching tools")


@router.post("/refresh/{service_path:path}")
async def refresh_service(
    service_path: str,
    user_context: Annotated[dict, Depends(enhanced_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Refresh service health and tool information (requires health_check_service permission)."""
    from ..health.service import health_service

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    server_info = await server_service.get_server_info(service_path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    service_name = server_info["server_name"]

    # Check if user has health_check_service permission for this specific service
    if not user_has_asset_permission("server", "health_check", service_name, user_context):
        logger.warning(
            f"User {user_context['username']} attempted to refresh service {service_name} without health_check_service permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to refresh {service_name}",
        )

    # For non-admin users, check if they have access to this specific server
    if not user_context["is_admin"]:
        if not await server_service.user_can_access_server_path(
            service_path, user_context["accessible_servers"]
        ):
            logger.warning(
                f"User {user_context['username']} attempted to refresh service {service_path} without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Check if service is enabled
    is_enabled = await server_service.is_service_enabled(service_path)
    if not is_enabled:
        raise HTTPException(status_code=400, detail="Cannot refresh disabled service")

    # Local (stdio) servers have no HTTP endpoint to refresh against. Mirror
    # the health-service short-circuit and return LOCAL immediately rather
    # than the misleading "no proxy URL" 500.
    if server_info.get("deployment") == DeploymentType.LOCAL:
        return {
            "message": f"Service {service_path} is local — no remote check performed",
            "service_path": service_path,
            "status": HealthStatus.LOCAL,
            "last_checked_iso": None,
            "num_tools": server_info.get("num_tools", 0),
        }

    proxy_pass_url = server_info.get("proxy_pass_url")
    if not proxy_pass_url:
        raise HTTPException(status_code=500, detail="Service has no proxy URL configured")

    logger.info(
        f"Refreshing service {service_path} at {redact_url(proxy_pass_url)} "
        f"by user '{user_context['username']}'"
    )

    try:
        # Perform immediate health check. Use health_status to avoid shadowing
        # fastapi.status (imported at module level).
        health_status, last_checked_dt = await health_service.perform_immediate_health_check(
            service_path
        )
        last_checked_iso = last_checked_dt.isoformat() if last_checked_dt else None
        logger.info(
            f"Manual refresh health check for {service_path} completed. Status: {health_status}"
        )

        # Flush nginx config immediately (manual refresh should take effect now)
        from ..core.nginx_service import nginx_reload_scheduler

        nginx_reload_scheduler.mark_dirty()
        await nginx_reload_scheduler.flush_now()

    except Exception as e:
        logger.error(f"ERROR during manual refresh check for {service_path}: {e}")
        # Still broadcast the error state
        await health_service.broadcast_health_update(service_path)
        # Generic detail: the exception is logged above.
        raise HTTPException(status_code=500, detail="Refresh check failed")

    # Update DocumentDB search index
    try:
        from ..repositories.factory import get_search_repository

        search_repo = get_search_repository()
        await search_repo.index_server(service_path, server_info, is_enabled)
    except Exception as e:
        logger.warning(f"Failed to update search index for {service_path}: {e}")

    # Broadcast the updated status
    await health_service.broadcast_health_update(service_path)

    logger.info(f"Service '{service_path}' refreshed by user '{user_context['username']}'")
    return {
        "message": f"Service {service_path} refreshed successfully",
        "service_path": service_path,
        "status": health_status,
        "last_checked_iso": last_checked_iso,
        "num_tools": server_info.get("num_tools", 0),
    }


async def _add_server_to_groups_impl(
    server_name: str,
    group_names: str,
) -> JSONResponse:
    """
    Internal implementation for adding server to groups.

    This function contains the business logic for adding a server to groups
    and can be called from both Basic Auth and JWT endpoints.
    """
    from ..services.scope_service import add_server_to_groups

    # Parse group names from comma-separated string
    groups = [group.strip() for group in group_names.split(",") if group.strip()]
    if not groups:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid group names provided",
        )

    # Convert server name to path format
    server_path = f"/{server_name}" if not server_name.startswith("/") else server_name

    try:
        success = await add_server_to_groups(server_path, groups)

        if success:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Server successfully added to groups",
                    "server_path": server_path,
                    "groups": groups,
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to add server to groups",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error adding server {server_path} to groups {groups}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/internal/add-to-groups")
async def internal_add_server_to_groups(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    server_name: Annotated[str, Form()],
    group_names: Annotated[str, Form()],  # Comma-separated list
):
    """Internal endpoint to add a server to specific scopes groups (requires admin authentication)."""
    logger.info(f"Adding server to groups via internal endpoint by caller '{caller}'")

    # Call the shared implementation
    return await _add_server_to_groups_impl(server_name, group_names)


async def _remove_server_from_groups_impl(
    server_name: str,
    group_names: str,
) -> JSONResponse:
    """
    Internal implementation for removing server from groups.

    This function contains the business logic for removing a server from groups
    and can be called from both Basic Auth and JWT endpoints.
    """
    from ..services.scope_service import remove_server_from_groups

    # Parse group names from comma-separated string
    groups = [group.strip() for group in group_names.split(",") if group.strip()]
    if not groups:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid group names provided",
        )

    # Convert server name to path format
    server_path = f"/{server_name}" if not server_name.startswith("/") else server_name

    try:
        success = await remove_server_from_groups(server_path, groups)

        if success:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Server successfully removed from groups",
                    "server_path": server_path,
                    "groups": groups,
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to remove server from groups",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error removing server {server_path} from groups {groups}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/internal/remove-from-groups")
async def internal_remove_server_from_groups(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    server_name: Annotated[str, Form()],
    group_names: Annotated[str, Form()],  # Comma-separated list
):
    """Internal endpoint to remove a server from specific scopes groups (requires admin authentication)."""
    logger.info(f"Removing server from groups via internal endpoint by caller '{caller}'")

    # Call the shared implementation
    return await _remove_server_from_groups_impl(server_name, group_names)


@router.get("/internal/list")
async def internal_list_services(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
):
    """Internal service listing endpoint for mcpgw-server (requires admin authentication)."""
    logger.debug("INTERNAL LIST: Function called - starting execution")

    logger.info(f"Internal service list request from caller '{caller}'")

    # Get all servers (admin access - no permission filtering)
    all_servers = await server_service.get_all_servers()

    logger.debug(f"INTERNAL LIST: Found {len(all_servers)} servers")

    # Transform the data to include enabled status and health information
    services = []
    for service_path, server_info in all_servers.items():
        from ..health.service import health_service

        # Fetch enabled status before health check to avoid race condition (Issue #612)
        is_enabled = await server_service.is_service_enabled(service_path)

        # Get real health status from health service
        health_data = health_service._get_service_health_data(
            service_path,
            {**server_info, "is_enabled": is_enabled},
        )

        service_data = {
            "server_name": server_info.get("server_name", "Unknown"),
            "path": service_path,
            "description": server_info.get("description", ""),
            "proxy_pass_url": server_info.get("proxy_pass_url", ""),
            "is_enabled": is_enabled,
            "tags": server_info.get("tags", []),
            "num_tools": server_info.get("num_tools", 0),
            "license": server_info.get("license", "N/A"),
            "health_status": health_data["status"],
            "last_checked_iso": health_data["last_checked_iso"],
            "tool_list": server_info.get("tool_list", []),
        }
        services.append(service_data)

    logger.debug(f"INTERNAL LIST: Returning {len(services)} services")
    logger.info(
        f"Internal service list completed for caller '{caller}' - returned {len(services)} services"
    )

    return JSONResponse(
        status_code=200,
        content={"services": services, "total_count": len(services)},
    )


@router.post("/internal/create-group")
async def internal_create_group(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    group_name: Annotated[str, Form()],
    description: Annotated[str, Form()] = "",
    create_in_idp: Annotated[bool, Form()] = False,
):
    """Internal endpoint to create a new group in both IdP and scopes repository (requires admin authentication)."""
    logger.info(f"Creating group '{group_name}' via internal endpoint by caller '{caller}'")

    # Call the shared implementation
    return await _create_group_impl(group_name, description, create_in_idp)


@router.post("/internal/delete-group")
async def internal_delete_group(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    group_name: Annotated[str, Form()],
    delete_from_keycloak: Annotated[bool, Form()] = True,
    force: Annotated[bool, Form()] = False,
):
    """Internal endpoint to delete a group from both Keycloak and scopes (requires admin authentication)."""
    logger.info(f"Deleting group '{group_name}' via internal endpoint by caller '{caller}'")

    # Call the shared implementation
    return await _delete_group_impl(group_name, delete_from_idp=delete_from_keycloak, force=force)


async def _list_groups_impl(
    include_idp: bool = True,
    include_scopes: bool = True,
) -> JSONResponse:
    """
    Internal implementation for listing groups.

    This function contains the business logic for listing groups
    and can be called from both Basic Auth and JWT endpoints.
    Uses the IAMManager abstraction to support any identity provider.
    """
    from ..services.scope_service import list_groups
    from ..utils.iam_manager import get_iam_manager

    try:
        result: dict[str, Any] = {
            "keycloak_groups": [],
            "scopes_groups": {},
            "synchronized": [],
            "keycloak_only": [],
            "scopes_only": [],
        }

        # Get groups from identity provider (Keycloak, Entra ID, etc.)
        idp_group_names = set()
        if include_idp:
            try:
                iam = get_iam_manager()
                idp_groups = await iam.list_groups()
                result["keycloak_groups"] = [
                    {
                        "name": group.get("name"),
                        "id": group.get("id"),
                        "path": group.get("path", ""),
                    }
                    for group in idp_groups
                ]
                idp_group_names = {group.get("name") for group in idp_groups}
                logger.info(f"Found {len(idp_groups)} groups in identity provider")
            except Exception as e:
                logger.error(f"Failed to list identity provider groups: {e}")
                result["keycloak_error"] = "Failed to list identity provider groups"

        # Get groups from scopes (file or OpenSearch based on STORAGE_BACKEND)
        scopes_group_names = set()
        if include_scopes:
            try:
                scopes_data = await list_groups()
                result["scopes_groups"] = scopes_data
                scopes_group_names = set(scopes_data.keys())
                logger.info(f"Found {len(scopes_group_names)} groups in scopes")
            except Exception as e:
                logger.error(f"Failed to list scopes groups: {e}")
                result["scopes_error"] = "Failed to list scopes groups"

        # Find synchronized and out-of-sync groups
        if include_idp and include_scopes:
            result["synchronized"] = list(idp_group_names & scopes_group_names)
            result["keycloak_only"] = list(idp_group_names - scopes_group_names)
            result["scopes_only"] = list(scopes_group_names - idp_group_names)

        return JSONResponse(status_code=200, content=result)

    except Exception as e:
        logger.exception("Error listing groups")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.get("/internal/list-groups")
async def internal_list_groups(
    request: Request,
    caller: Annotated[str, Depends(validate_internal_auth)],
    include_keycloak: bool = True,
    include_scopes: bool = True,
):
    """Internal endpoint to list groups from Keycloak and/or scopes (requires admin authentication)."""
    logger.info(f"Listing groups via internal endpoint by caller '{caller}'")

    # Call the shared implementation
    return await _list_groups_impl(include_idp=include_keycloak, include_scopes=include_scopes)


@router.post("/tokens/generate")
async def generate_user_token(
    request: Request,
    user_context: Annotated[dict, Depends(enhanced_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Generate a JWT token for the authenticated user.

    Request body should contain:
    {
        "requested_scopes": ["scope1", "scope2"],  // Optional, defaults to user's current scopes
        "expires_in_hours": 8,                     // Optional, defaults to 8 hours
        "description": "Token for automation"      // Optional description
    }

    Returns:
        Generated JWT token with expiration info

    Raises:
        HTTPException: If request fails or user lacks permissions
    """
    try:
        # Parse request body
        try:
            body = await request.json()
        except Exception as e:
            logger.warning(f"Invalid JSON in token generation request: {e}")
            raise HTTPException(status_code=400, detail="Invalid JSON in request body")

        requested_scopes = body.get("requested_scopes", [])
        # Omitted lifetime falls back to the configured default (MCP_TOKEN_DEFAULT_TTL_HOURS).
        expires_in_hours = body.get("expires_in_hours", settings.mcp_token_default_ttl_hours)
        description = body.get("description", "")
        resource = body.get("resource")

        # Validate expires_in_hours against the configured maximum
        # (MCP_TOKEN_MAX_TTL_HOURS; itself bounded to a 7-day ceiling by settings).
        max_ttl_hours = settings.mcp_token_max_ttl_hours
        if (
            not isinstance(expires_in_hours, int)
            or isinstance(expires_in_hours, bool)
            or expires_in_hours <= 0
            or expires_in_hours > max_ttl_hours
        ):
            raise HTTPException(
                status_code=400,
                detail=f"expires_in_hours must be an integer between 1 and {max_ttl_hours}",
            )

        # Validate requested_scopes
        if requested_scopes and not isinstance(requested_scopes, list):
            raise HTTPException(
                status_code=400, detail="requested_scopes must be a list of strings"
            )

        # Validate resource-bound token request.
        # If ``resource`` is present, verify the user can actually reach that
        # resource today. Refuse to mint a binding the user could not use,
        # so a bound token never grants more than the user already has.
        if resource is not None:
            if not isinstance(resource, dict):
                raise HTTPException(
                    status_code=400,
                    detail="resource must be an object with 'type' and 'id' fields",
                )
            resource_type = resource.get("type")
            resource_id = resource.get("id")
            if not resource_type or not resource_id:
                raise HTTPException(
                    status_code=400,
                    detail="resource must include both 'type' and 'id' fields",
                )

            from ..auth.resource_binding import (
                RESOURCE_TYPES,
                validate_user_can_bind_resource,
            )

            if resource_type not in RESOURCE_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Invalid resource type '{resource_type}'. "
                        f"Must be one of: {', '.join(RESOURCE_TYPES)}"
                    ),
                )

            # Reject path traversal, URL-encoded payloads, and control
            # characters at the registry boundary, before calling the auth
            # server. Mirrors the Pydantic validator in
            # auth_server.server::ResourceBinding.
            if ".." in resource_id or "%" in resource_id:
                raise HTTPException(
                    status_code=400,
                    detail=("resource.id must not contain '..' or percent-encoded characters"),
                )
            if any(ord(c) < 0x20 or ord(c) == 0x7F for c in resource_id):
                raise HTTPException(
                    status_code=400,
                    detail="resource.id must not contain control characters",
                )

            allowed = await validate_user_can_bind_resource(
                resource_type=resource_type,
                resource_id=resource_id,
                user_context=user_context,
            )
            if not allowed:
                logger.warning(
                    f"User '{user_context['username']}' attempted to bind token to "
                    f"inaccessible resource {resource_type}:{resource_id}"
                )
                # Audit the denied binding attempt. The dedicated ``token_mint``
                # stream is emitted at the auth-server signing point and only
                # covers mints that reach it; a binding the registry refuses
                # here never reaches that point. Record the denied attempt (with
                # the target resource and a failure outcome) in the registry_api
                # stream so "user tried to bind a token to a resource they lack
                # access to" is not lost from the audit trail.
                set_audit_action(
                    request,
                    "create",
                    "resource_bound_token",
                    resource_id=f"{resource_type}:{resource_id}",
                    description=(
                        f"Denied resource-bound token mint for "
                        f"{resource_type}:{resource_id}: user lacks access"
                    ),
                    metadata={
                        "mint_outcome": "failure",
                        "failure_reason": "forbidden_resource",
                    },
                )
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Cannot bind token to {resource_type}:{resource_id}: "
                        "user does not have access to this resource"
                    ),
                )

        # Record the mint *intent* in the audit trail. Distinguish bound tokens
        # (with their resource binding) from user tokens so reviewers can
        # tell which mints were scoped to a single resource vs. issued
        # with full user scope. The auth-server outcome is attached after the
        # HTTP call returns (see the enrichment block below).
        if resource is not None:
            set_audit_action(
                request,
                "create",
                "resource_bound_token",
                resource_id=f"{resource_type}:{resource_id}",
                description=(f"Mint resource-bound token for {resource_type}:{resource_id}"),
            )
        else:
            set_audit_action(
                request,
                "create",
                "user_token",
                resource_id=user_context["username"],
                description="Mint user token (unrestricted within scopes)",
            )

        # Get full session data to include stored OAuth tokens
        from ..auth.dependencies import get_user_session_data

        try:
            session_cookie = request_session_cookie(request)
            logger.info(f"Session cookie present: {bool(session_cookie)}")
            session_data = await get_user_session_data(session_cookie)
            logger.info(
                f"Session data extracted: auth_method={session_data.get('auth_method')}, "
                f"provider={session_data.get('provider')}, "
                f"has_id_token={bool(session_data.get('id_token'))}"
            )
        except Exception as e:
            logger.warning(f"Could not get session data for tokens: {e}")
            session_data = {}

        # Prepare request to auth server
        # Include user identity info for self-signed JWT generation
        auth_request = {
            "user_context": {
                "username": user_context["username"],
                "email": user_context.get("email", session_data.get("email", "")),
                "scopes": user_context["scopes"],
                "groups": user_context["groups"],
                "provider": user_context.get("provider", session_data.get("provider")),
                "auth_method": user_context.get("auth_method", session_data.get("auth_method")),
                # Forward the opaque server-side session id so the auth server can
                # reconcile the minted groups/scopes against the authoritative
                # session record rather than trusting the body. Omitted (None) for
                # non-session-backed callers, in which case the auth server uses
                # the supplied context as-is.
                "session_id": user_context.get("session_id"),
            },
            "requested_scopes": requested_scopes,
            "expires_in_hours": expires_in_hours,
            "description": description,
            "correlation_id": sanitize_correlation_id(request.headers.get("X-Correlation-ID")),
        }

        if resource is not None:
            auth_request["resource"] = {
                "type": resource["type"],
                "id": resource["id"],
            }

        # Call auth server internal API. The /internal/tokens endpoint is
        # only reachable to callers by signing a short-lived internal JWT (see
        # registry/auth/internal.py for the token contract).
        from ..auth.internal import generate_internal_token

        internal_token = generate_internal_token(
            subject="registry-service",
            purpose="generate-token",
        )

        async with httpx.AsyncClient() as client:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {internal_token}",
            }

            auth_server_url = settings.auth_server_url
            response = await client.post(
                f"{auth_server_url}/internal/tokens",
                json=auth_request,
                headers=headers,
                timeout=10.0,
            )

            set_audit_action(
                request,
                "create",
                "resource_bound_token" if resource is not None else "user_token",
                resource_id=(
                    f"{resource_type}:{resource_id}"
                    if resource is not None
                    else user_context["username"]
                ),
                description=(
                    f"Mint resource-bound token for {resource_type}:{resource_id}"
                    if resource is not None
                    else "Mint user token (unrestricted within scopes)"
                ),
                metadata={
                    "auth_server_status": response.status_code,
                    "mint_outcome": "success" if response.status_code == 200 else "failure",
                },
            )

            if response.status_code == 200:
                token_data = response.json()
                logger.info(f"Successfully generated token for user '{user_context['username']}'")

                # Guard against a silent downgrade on a mixed-version deploy. Refuse
                # to hand the user a token they believed was bound when it
                # actually isn't. The auth-server is a trusted internal
                # service, so we decode without signature verification —
                # the check is against accidental downgrade, not forgery.
                if resource is not None:
                    access_token = token_data.get("access_token")
                    try:
                        import jwt as _pyjwt

                        unverified_claims = _pyjwt.decode(
                            access_token or "",
                            options={"verify_signature": False},
                        )
                    except _pyjwt.InvalidTokenError:
                        # ``InvalidTokenError`` is the base class for all
                        # pyjwt decode/validation errors — narrower than a
                        # blanket ``Exception`` so an unexpected failure
                        # mode (network layer, etc.) still bubbles up.
                        logger.error(
                            "Could not decode token returned by auth-server; "
                            "treating as downgrade for resource-bound mint"
                        )
                        raise HTTPException(
                            status_code=500,
                            detail=(
                                "Auth server returned an unparseable token. "
                                "Resource binding could not be confirmed."
                            ),
                            headers={"Connection": "close"},
                        )
                    from ..auth.resource_binding import TOKEN_KIND_CLAIM, TokenKind

                    returned_kind = unverified_claims.get(TOKEN_KIND_CLAIM)
                    if returned_kind != TokenKind.RESOURCE:
                        logger.error(
                            "Resource-bound mint request but auth-server returned "
                            f"token_kind={returned_kind!r}; likely a mixed-version "
                            "deploy where auth-server is older than registry. "
                            "Refusing to hand back an unbound token."
                        )
                        raise HTTPException(
                            status_code=500,
                            detail=(
                                "Auth server did not apply the requested resource "
                                "binding. Check that the auth-server has been "
                                "upgraded to the current version."
                            ),
                            headers={"Connection": "close"},
                        )

                # Format response to match expected structure (including refresh token)
                formatted_response = {
                    "success": True,
                    "tokens": {
                        "access_token": token_data.get("access_token"),
                        "refresh_token": token_data.get("refresh_token"),
                        "expires_in": token_data.get("expires_in"),
                        "refresh_expires_in": token_data.get("refresh_expires_in"),
                        "token_type": token_data.get("token_type", "Bearer"),  # nosec B105 - OAuth2 standard token type per RFC 6750
                        "scope": token_data.get("scope", ""),
                    },
                    "client_id": "user-generated",
                    # Legacy fields for backward compatibility
                    "token_data": token_data,
                    "user_scopes": user_context["scopes"],
                    "requested_scopes": requested_scopes or user_context["scopes"],
                }

                # Add provider-specific metadata
                auth_provider = getattr(settings, "auth_provider", "").lower()
                if auth_provider == "keycloak":
                    formatted_response["keycloak_url"] = (
                        getattr(settings, "keycloak_url", None) or "http://keycloak:8080"
                    )
                    formatted_response["realm"] = (
                        getattr(settings, "keycloak_realm", None) or "mcp-gateway"
                    )
                elif auth_provider == "auth0":
                    formatted_response["auth0_domain"] = getattr(settings, "auth0_domain", None)
                elif auth_provider == "cognito":
                    formatted_response["cognito_user_pool_id"] = getattr(
                        settings, "cognito_user_pool_id", None
                    )
                elif auth_provider == "entra":
                    formatted_response["entra_tenant_id"] = getattr(
                        settings, "entra_tenant_id", None
                    )

                return formatted_response
            logger.warning(f"Auth server token request failed status={response.status_code}")
            raise HTTPException(
                status_code=response.status_code,
                detail="Token generation failed",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            f"Unexpected token generation failure user={user_context['username']} type={type(e).__name__}",
        )
        raise HTTPException(status_code=500, detail="Internal error generating token")


# ============================================================================
# NEW API: /api/servers/* endpoints with JWT Bearer Token Authentication
# ============================================================================
# These are the modern, JWT-authenticated equivalents of the /api/internal/*
# endpoints. They use Depends(nginx_proxied_auth) for authentication and
# support fine-grained permission checks via user context.
#
# Architecture:
# - Both /api/internal/* and /api/servers/* call the same internal functions
# - No code duplication; external API simply wraps existing endpoints
# - User context from JWT is passed through for audit logging
#
# Migration Path:
# Phase 1 (Now): Both endpoints work identically with same business logic
# Phase 2 (Future): Clients migrate to /api/servers/*
# Phase 3 (Future): /api/internal/* deprecated with sunset headers
# Phase 4 (Future): /api/internal/* removed in major version


@router.post(
    "/servers/register",
    responses={409: {"description": "Registration conflicts with the current server record."}},
)
async def register_service_api(
    request: Request,
    name: Annotated[str, Form()],
    description: Annotated[str, Form()],
    path: Annotated[str, Form()],
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    proxy_pass_url: Annotated[str | None, Form()] = None,
    tags: Annotated[str, Form()] = "",
    num_tools: Annotated[int, Form()] = 0,
    license_str: Annotated[str, Form(alias="license")] = "N/A",
    overwrite: Annotated[bool, Form()] = True,
    auth_provider: Annotated[str | None, Form()] = None,
    auth_scheme: Annotated[str, Form()] = "none",
    auth_credential: Annotated[str | None, Form()] = None,
    auth_header_name: Annotated[str | None, Form()] = None,
    custom_headers: Annotated[str | None, Form()] = None,
    transport: Annotated[str | None, Form()] = None,
    supported_transports: Annotated[str | None, Form()] = None,
    headers: Annotated[str | None, Form()] = None,
    tool_list_json: Annotated[str | None, Form()] = None,
    mcp_endpoint: Annotated[str | None, Form()] = None,
    sse_endpoint: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form()] = None,
    id: Annotated[str | None, Form()] = None,
    version: Annotated[str | None, Form()] = None,
    status: Annotated[str | None, Form()] = None,
    provider_organization: Annotated[str | None, Form()] = None,
    provider_url: Annotated[str | None, Form()] = None,
    source_created_at: Annotated[str | None, Form()] = None,
    source_updated_at: Annotated[str | None, Form()] = None,
    external_tags: Annotated[str | None, Form()] = None,
    deployment: Annotated[str, Form()] = "remote",
    local_runtime: Annotated[str | None, Form()] = None,
    visibility: Annotated[str, Form()] = "public",
    allowed_groups: Annotated[str | None, Form()] = None,
    oauth_client_id: Annotated[str | None, Form()] = None,
    append_mcp_path: Annotated[bool | None, Form()] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Register a service via JWT Bearer Token authentication (External API).

    Supports both deployment types:
    - Remote (default): proxy_pass_url required, registry proxies HTTP requests.
    - Local: local_runtime JSON required (admin-only). Registry stores the
      launch recipe for stdio MCP servers; it does NOT execute the server.

    **The registered server comes back disabled.** `register_server` (the shared
    service method this and every other registration route calls) persists a new
    server with `is_enabled` defaulting to `False`
    (`registry/repositories/documentdb/server_repository.py`), so it is excluded
    from default search results and the gateway route until enabled. Call
    `POST /api/servers/toggle` (or use the Dashboard's toggle switch) to enable
    it. The one route that auto-enables on registration is the legacy, internal
    `POST /api/internal/register`, used only by mcpgw-server.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token. Local registration requires admin.

    **Request body (form data):**
    - `name` (required): Service name
    - `description` (required): Service description
    - `path` (required): Service path (e.g., /myservice)
    - `deployment` (optional): 'remote' (default) or 'local'
    - `proxy_pass_url` (required for remote): Proxy URL (e.g., http://localhost:8000)
    - `local_runtime` (required for local): JSON-encoded launch recipe
    - `tags` (optional): Comma-separated tags
    - `num_tools` (optional): Number of tools
    - `license` (optional): License name
    - `overwrite` (optional): Overwrite if exists (boolean, default true)
    - `auth_scheme` (optional): Auth scheme (none, bearer, api_key). Forced to 'none' for local.
    - `auth_credential` (optional): Plaintext credential (encrypted before storage)
    - `mcp_endpoint` (optional): Full URL for custom MCP endpoint (remote only)
    - `sse_endpoint` (optional): Full URL for custom SSE endpoint (remote only)
    - `metadata` (optional): JSON string of custom metadata
    - `version` (optional): Server version (e.g., v1.0.0)
    - `status` (optional): Lifecycle status (active, deprecated, draft, beta)
    - `oauth_client_id` (optional): Per-server public OAuth client_id advertised in
      the Connect config so IDEs run the OAuth/PKCE login instead of embedding a
      static token. Overrides the registry-wide IDE_OAUTH_CLIENT_ID default.
    - `append_mcp_path` (optional, bool): Force/suppress the trailing '/mcp' transport
      segment on the gateway Connect URL. Omit to auto-detect from proxy_pass_url;
      set false for root-endpoint servers (e.g. AWS Knowledge) that serve MCP at the
      server path itself.

    **Example (remote):**
    ```bash
    curl -X POST https://registry.example.com/api/servers/register \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "name=My Service" \\
      -F "description=My MCP Service" \\
      -F "path=/myservice" \\
      -F "proxy_pass_url=http://localhost:8000"
    ```

    **Example (local):**
    ```bash
    curl -X POST https://registry.example.com/api/servers/register \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "name=My Local MCP" \\
      -F "description=Stdio MCP server" \\
      -F "path=/my-local-mcp" \\
      -F "deployment=local" \\
      -F 'local_runtime={"type":"npx","package":"@acme/mcp","version":"1.0.0","args":[],"env":{},"required_env":["API_KEY"]}'
    ```
    """
    # Set audit action for server registration
    set_audit_action(
        request, "create", "server", resource_id=path, description=f"Register server {name}"
    )

    # The Form parameter `status` shadows the imported fastapi.status
    # module inside this function; alias it locally so we can still raise
    # with named status codes.
    from fastapi import status as fastapi_status

    from ..utils.local_runtime_validation import (
        add_unpinned_warning_tag,
        parse_and_validate_local_runtime,
        validate_deployment_shape,
    )

    if deployment not in ("remote", "local"):
        raise HTTPException(
            status_code=fastapi_status.HTTP_400_BAD_REQUEST,
            detail="deployment must be 'remote' or 'local'",
        )

    is_local = deployment == DeploymentType.LOCAL

    # Authorization: local registration requires admin (distributes executable
    # launch recipes); remote registration requires the register_service UI
    # permission, matching the legacy session/UI route POST /register.
    if is_local:
        if not user_context.get("is_admin"):
            raise HTTPException(
                status_code=fastapi_status.HTTP_403_FORBIDDEN,
                detail="Local server registration requires admin privileges",
            )
    else:
        ui_permissions = user_context.get("ui_permissions", {})
        if not ui_permissions.get("register_service"):
            logger.warning(
                f"User '{user_context.get('username')}' attempted API register "
                f"without register_service permission"
            )
            raise HTTPException(
                status_code=fastapi_status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to register new services",
            )

    logger.info(
        f"API register service request from user '{user_context.get('username')}' "
        f"for service '{name}' (deployment={deployment})"
    )

    # Shape validation + local_runtime parsing (shared with /api/register)
    validate_deployment_shape(
        is_local=is_local,
        proxy_pass_url=proxy_pass_url,
        local_runtime=local_runtime,
    )
    local_runtime_obj = parse_and_validate_local_runtime(local_runtime) if is_local else None

    # Validate path format
    if not path.startswith("/"):
        path = "/" + path
    logger.warning(f"SERVERS REGISTER: Validated path: {path}")

    # Process tags
    tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()] if tags else []

    # Process supported_transports
    if supported_transports:
        try:
            transports_list = (
                json.loads(supported_transports)
                if supported_transports.startswith("[")
                else [t.strip() for t in supported_transports.split(",")]
            )
        except Exception as e:
            logger.warning(
                f"SERVERS REGISTER: Failed to parse supported_transports, using default: {e}"
            )
            transports_list = ["streamable-http"]
    else:
        transports_list = ["streamable-http"]

    # Process headers
    headers_list = []
    if headers:
        try:
            headers_list = json.loads(headers) if isinstance(headers, str) else headers
        except Exception as e:
            logger.warning(
                f"SERVERS REGISTER: Failed to parse headers type={type(e).__name__}",
            )

    # Process tool_list
    tool_list = []
    if tool_list_json:
        try:
            tool_list = (
                json.loads(tool_list_json) if isinstance(tool_list_json, str) else tool_list_json
            )
        except Exception as e:
            logger.warning(f"SERVERS REGISTER: Failed to parse tool_list_json: {e}")

    # Validate auth_scheme (remote only; local servers force auth_scheme=none)
    if not is_local and auth_scheme not in VALID_AUTH_SCHEMES:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid auth_scheme",
                "reason": f"auth_scheme must be one of: {VALID_AUTH_SCHEMES}",
            },
        )

    # Local servers get supplementary tags pre-persist
    if is_local and local_runtime_obj is not None:
        tag_list = add_unpinned_warning_tag(local_runtime_obj.model_dump(), tag_list)
        if "security-pending-local" not in tag_list:
            tag_list.append("security-pending-local")

    # Resolve caller-supplied id (or auto-generate). Like the /register form
    # route, this JSON route has no Pydantic model guarding it, so
    # resolve_asset_id is the only id validation -- map InvalidAssetIdError to 422.
    # The feature-flag gate raises a subclass, so it maps to 422 here too.
    try:
        check_caller_supplied_id_allowed(id, settings.allow_caller_supplied_asset_id)
        resolved_id = resolve_asset_id(id)
    except InvalidAssetIdError as e:
        raise HTTPException(
            status_code=fastapi_status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid asset id: {e}",
        )
    if id is not None:
        logger.info(f"Honoring caller-supplied id for server '{name}'")
        ASSET_ID_SUPPLIED_TOTAL.labels(asset_type="server").inc()

    server_entry: dict[str, Any] = {
        "id": resolved_id,
        "server_name": name,
        "description": description,
        "path": path,
        "tags": tag_list,
        "num_tools": len(tool_list) if tool_list else num_tools,
        "license": license_str,
        "tool_list": tool_list,
        "deployment": deployment,
        "registered_by": user_context.get("username"),
        "metadata": {},
    }

    # Deployment-specific fields
    if is_local:
        server_entry["local_runtime"] = local_runtime_obj.model_dump()
        server_entry["auth_scheme"] = "none"
    else:
        server_entry["proxy_pass_url"] = proxy_pass_url
        server_entry["supported_transports"] = transports_list
        if transport:
            server_entry["transport"] = transport
        server_entry["auth_scheme"] = auth_scheme
        if auth_provider:
            server_entry["auth_provider"] = auth_provider
        if headers_list:
            server_entry["headers"] = headers_list
        if auth_header_name:
            server_entry["auth_header_name"] = auth_header_name
        if mcp_endpoint:
            server_entry["mcp_endpoint"] = mcp_endpoint
        if sse_endpoint:
            server_entry["sse_endpoint"] = sse_endpoint

    # Visibility and access control. Mirror the legacy POST /register
    # handler: normalize and validate the value (rejecting unknown values
    # and enforcing 'group-restricted' carries at least one group), then
    # always persist it so GET responses don't surface a misleading null
    # when the caller chose the default "public".
    visibility, allowed_groups_list = _validate_visibility_and_groups(visibility, allowed_groups)
    server_entry["visibility"] = visibility
    if allowed_groups_list:
        server_entry["allowed_groups"] = allowed_groups_list

    # Per-server Connect-config overrides (token-less IDE OAuth login + /mcp path).
    # None = unset (auto-detect / fall back to the registry-wide default).
    if oauth_client_id is not None:
        server_entry["oauth_client_id"] = oauth_client_id
    if append_mcp_path is not None:
        server_entry["append_mcp_path"] = append_mcp_path

    if version:
        server_entry["version"] = version

    # Apply the enforced-status policy (Issue #1330): when
    # REGISTRATION_ENFORCED_STATUS is set, a missing status is forced to it and
    # a mismatched status is rejected with 400. The Form param is named `status`
    # so the FastAPI status module is aliased as fastapi_status in this handler.
    try:
        effective_status = enforce_registration_status(status, "server")
    except EnforcedStatusError as e:
        raise HTTPException(
            status_code=fastapi_status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    if effective_status:
        server_entry["status"] = effective_status

    # Add provider information. A half-filled pair is rejected with a 400
    # naming the missing field.
    provider_entry = _build_provider_entry(provider_organization, provider_url)
    if provider_entry is not None:
        server_entry["provider"] = provider_entry

    # Add source timestamps
    if source_created_at:
        try:
            from datetime import datetime

            # Validate ISO format
            datetime.fromisoformat(source_created_at.replace("Z", "+00:00"))
            server_entry["source_created_at"] = source_created_at
        except ValueError:
            logger.warning(f"Invalid source_created_at format: {source_created_at}")

    if source_updated_at:
        try:
            from datetime import datetime

            datetime.fromisoformat(source_updated_at.replace("Z", "+00:00"))
            server_entry["source_updated_at"] = source_updated_at
        except ValueError:
            logger.warning(f"Invalid source_updated_at format: {source_updated_at}")

    # Add external tags
    if external_tags:
        external_tags_list = [tag.strip() for tag in external_tags.split(",") if tag.strip()]
        if external_tags_list:
            server_entry["external_tags"] = external_tags_list

    # Normalize metadata before admission control so the gate evaluates what is stored.
    if metadata:
        try:
            parsed_metadata = (
                parse_metadata_json(metadata) if isinstance(metadata, str) else metadata
            )
            server_entry["metadata"] = _coerce_metadata_to_dict(parsed_metadata, path)
        except json.JSONDecodeError:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Invalid metadata",
                    "reason": "metadata must be valid JSON",
                    "detail": "Provide metadata as a JSON string",
                },
            )
        except MetadataLimitError as e:
            limit_error = _metadata_decode_violation(e, path)
        else:
            limit_error = _metadata_limit_violation(server_entry["metadata"], path)
        if limit_error:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "Invalid metadata",
                    "reason": limit_error,
                    "detail": "Reduce the metadata to fit the limit and register again",
                },
            )

    # Registration gate check (admission control, issue #809)
    gate_result = await check_registration_gate(
        asset_type="server",
        operation="register",
        source_api="/api/servers/register",
        registration_payload=server_entry,
        raw_headers=request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(f"Registration gate denied server '{name}': {gate_result.error_message}")
        raise HTTPException(
            status_code=403,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Encrypt credential before storage (if provided)
    if auth_credential and auth_scheme != "none":
        server_entry["auth_credential"] = auth_credential
        try:
            encrypt_credential_in_server_dict(server_entry)
        except ValueError as e:
            logger.error(f"Credential encryption failed type={type(e).__name__}")
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Credential encryption failed. Please ensure SECRET_KEY is configured.",
                },
            )

    # Custom headers: validate and encrypt
    validated_custom_headers = _parse_and_validate_custom_headers(custom_headers)
    if validated_custom_headers:
        from ..utils.credential_encryption import encrypt_custom_headers_in_server_dict

        server_entry["custom_headers"] = validated_custom_headers
        try:
            encrypt_custom_headers_in_server_dict(server_entry)
        except Exception as e:
            logger.error(f"Failed to encrypt custom headers type={type(e).__name__}")
            return JSONResponse(
                status_code=500,
                content={"error": "Failed to encrypt custom headers"},
            )

    # Check if server exists and handle overwrite/version logic
    existing_server = await server_service.get_server_info(path)
    _refuse_openapi_managed(existing_server, "replace")

    # Ownership guard: overwriting (or auto-versioning) an existing server
    # replaces another user's registration and can redirect its traffic. Only
    # the original owner (registered_by) or an admin may do so. Without this,
    # any user with registration permission could hijack any server by
    # re-registering at the same path. Mirrors the guard on the dedicated
    # update endpoint. Fails closed when ownership can't be established.
    if existing_server and (
        not user_context.get("is_admin")
        and existing_server.get("registered_by") != user_context.get("username")
    ):
        logger.warning(
            f"SERVERS REGISTER: User {user_context.get('username')} attempted to "
            f"overwrite server {path} owned by {existing_server.get('registered_by')}"
        )
        return JSONResponse(
            status_code=403,
            content={
                "error": "Service registration failed",
                "reason": "You can only overwrite servers you registered",
                "detail": f"Server at path '{path}' is owned by another user",
            },
        )

    # If server exists with a different version, register_server will auto-create new version
    # Only reject if overwrite=False AND it's the same version (or no version specified)
    if existing_server and not overwrite:
        existing_version = existing_server.get("version", "v1.0.0")
        new_version = version
        # If versions are different, let register_server handle it as a new version
        if not new_version or new_version == existing_version:
            logger.warning(
                f"SERVERS REGISTER: Server exists with same version and overwrite=False for path {path}"
            )
            return JSONResponse(
                status_code=409,
                content={
                    "error": "Service registration failed",
                    "reason": f"A service with path '{path}' already exists with version {existing_version}",
                    "detail": "Use overwrite=true to replace, or specify a different version",
                },
            )

    try:
        # Register service (use update_server if overwriting, otherwise register_server)
        if existing_server and overwrite:
            logger.info(
                f"Overwriting existing server at path {path} by user {user_context.get('username')}"
            )
            # An overwrite never changes who owns the record: the stored
            # registered_by and owner fields stay as they are.
            _keep_stored_owner(server_entry)
            success = await server_service.update_server(
                path, server_entry, scan_on_registration=True
            )
            failure_reason = "Server overwrite failed"
            is_new_version = False
        else:
            server_entry.update(
                owner_fields_for_create(user_context, entity_type="server", path=path)
            )
            result = await server_service.register_server(server_entry, scan_on_registration=True)
            success = result["success"]
            failure_reason = result.get("message", "unknown error")
            is_new_version = result.get("is_new_version", False)

        if not success:
            logger.error("Service registration failed for %s: %s", path, failure_reason)
            return JSONResponse(
                status_code=409,
                content={
                    "error": "Service registration failed",
                    "detail": "Check server logs for more information",
                },
            )

        if is_new_version:
            logger.info(f"New version registered for {path} by user {user_context.get('username')}")
        else:
            logger.info(
                f"Service registered successfully via API: {path} by user {user_context.get('username')}"
            )
            # register_server defaults is_enabled to False (see the docstring
            # above), so the server exists but is excluded from default search
            # and the gateway route until it is toggled on. Trace this at the
            # one place every external-API registration passes through, so a
            # caller debugging "my new server isn't showing up" can tell this
            # is expected rather than a bug, without re-reading the service layer.
            logger.info(
                f"Service {path} registered disabled (is_enabled=False); "
                f"enable via POST /api/servers/toggle (or the Dashboard) before "
                f"it appears in default search results or the gateway route."
            )

        # Security scan (skipped for local stdio servers), health check and
        # registration webhook, shared with OpenAPI MCP servers (issue #2022).
        start_post_registration_tasks(
            path,
            proxy_pass_url,
            server_entry,
            user_context.get("username"),
            headers_list=headers_list,
            run_scan=not is_local,
        )

        return JSONResponse(
            status_code=201,
            content={
                "path": path,
                "name": name,
                "message": f"Service '{name}' registered successfully at path '{path}'",
            },
        )

    except UrlValidationError:
        # A URL the guard or the OpenAPI MCP ownership rule refused: the app's
        # handler answers 400 with the reason. The catch-all below would turn
        # it into a bare 500 that hides why the registration was refused.
        raise
    except Exception as e:
        logger.error(f"Service registration failed type={type(e).__name__}")
        raise HTTPException(status_code=500, detail="Service registration failed")


@router.patch("/servers/{server_path:path}/auth-credential")
async def update_server_auth_credential(
    request: Request,
    server_path: str,
    body: AuthCredentialUpdateRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Update the authentication credential for a registered server.

    Allows updating the auth scheme, credential, and custom header name
    for a backend MCP server without re-registering the entire server.

    **Authentication:** JWT Bearer token (via nginx X-User header)

    **Path parameter:**
    - `server_path`: Server path (e.g., /my-server)

    **Request body (JSON):**
    - `auth_scheme` (required): Authentication scheme (none, bearer, api_key)
    - `auth_credential` (optional): New credential. Required if auth_scheme is not 'none'.
    - `auth_header_name` (optional): Custom header name. Default: X-API-Key for api_key.
    """
    set_audit_action(
        request,
        "update",
        "server_credential",
        resource_id=server_path,
        description=f"Update auth credential for server {server_path}",
    )

    username = user_context.get("username", "unknown")
    logger.info(f"Auth credential update request for '{server_path}' by user '{username}'")

    # Normalize path
    if not server_path.startswith("/"):
        server_path = "/" + server_path

    # Look up the server first so the permission check can use its display name.
    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    _refuse_openapi_managed(existing_server, "change the credential of")
    if not existing_server:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Server not found",
                "reason": f"No server registered at path '{server_path}'",
            },
        )

    # Authorization: rewriting a backend credential is a server modification, so
    # require the same modify_service permission as PUT/PATCH /servers/{path}.
    # nginx_proxied_auth only authenticates; it does not authorize.
    _check_server_permission(
        "modify",
        existing_server.get("server_name", server_path),
        user_context,
    )

    # Ownership guard: overwriting a backend credential can hijack the server's
    # upstream connection, so only the original owner (registered_by) or an
    # admin may do it -- matching PUT /servers/{path}. A modify_service grant
    # alone is not sufficient: an operator can delegate it to non-owners. Fails
    # closed when ownership cannot be established.
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        logger.warning(
            f"User {username} attempted to update auth credential for server "
            f"{server_path} owned by {existing_server.get('registered_by')}"
        )
        return JSONResponse(
            status_code=403,
            content={
                "error": "Not authorized",
                "reason": "You can only modify servers you registered",
            },
        )

    # Validate auth_scheme
    if body.auth_scheme not in VALID_AUTH_SCHEMES:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid auth_scheme",
                "reason": f"auth_scheme must be one of: {VALID_AUTH_SCHEMES}",
            },
        )

    # 'oauth' (client_credentials) needs a token_url/client_id/scopes config this
    # request model doesn't carry; route it to the dedicated endpoint.
    if body.auth_scheme == "oauth":
        return JSONResponse(
            status_code=400,
            content={
                "error": "Use the oauth-config endpoint",
                "reason": "Configure auth_scheme 'oauth' via PUT /servers/{path}/oauth-config",
            },
        )

    # Any non-oauth scheme here clears a stored backend OAuth config so it can't
    # be silently re-activated later.
    existing_server["backend_oauth"] = None

    # Require credential when scheme is not 'none'
    if body.auth_scheme != "none" and not body.auth_credential:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Missing credential",
                "reason": "auth_credential is required when auth_scheme is not 'none'",
            },
        )

    # Build update dict
    existing_server["auth_scheme"] = body.auth_scheme
    credential_fields_to_unset: list[str] = []

    if body.auth_scheme == "none":
        # Clear credential fields when switching to none. These must be $unset, not
        # just popped: update_server merges with {"$set": doc}, so popping alone leaves
        # the ciphertext in the record and a later switch back to bearer with a blank
        # credential field would silently reactivate it.
        credential_fields_to_unset = [
            "auth_credential_encrypted",
            "auth_header_name",
            "credential_updated_at",
        ]
        existing_server.pop("auth_credential_encrypted", None)
        existing_server.pop("auth_header_name", None)
        existing_server.pop("credential_updated_at", None)
    else:
        # Set credential for encryption
        existing_server["auth_credential"] = body.auth_credential
        if body.auth_header_name:
            existing_server["auth_header_name"] = body.auth_header_name
        elif body.auth_scheme == "api_key":
            existing_server["auth_header_name"] = "X-API-Key"

        try:
            encrypt_credential_in_server_dict(existing_server)
        except ValueError as e:
            logger.error(f"Credential encryption failed type={type(e).__name__}")
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Credential encryption failed. Please ensure SECRET_KEY is configured.",
                },
            )

    # Save updated server
    success = await server_service.update_server(server_path, existing_server)
    if not success:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Update failed",
                "reason": "Failed to save updated server credentials",
            },
        )

    # $unset what the merge above could only omit (see credential_fields_to_unset).
    if credential_fields_to_unset:
        await server_service.remove_server_fields(server_path, credential_fields_to_unset)

    logger.info(
        f"Auth credential updated for '{server_path}' "
        f"(scheme={body.auth_scheme}) by user '{username}'"
    )

    return JSONResponse(
        status_code=200,
        content={
            "message": "Auth credentials updated successfully",
            "path": server_path,
            "auth_scheme": body.auth_scheme,
            "auth_header_name": existing_server.get("auth_header_name"),
        },
    )


def _backend_oauth_binding(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Return the fields of a backend OAuth config that its client secret is bound to.

    Args:
        config: A stored or newly built ``backend_oauth`` dict.

    Returns:
        A dict keyed by BACKEND_OAUTH_SECRET_BINDING_FIELDS, with the token URL
        normalized and the scopes sorted, so equal configs compare equal.
    """
    from ..schemas.proxy_mixin import credential_url_identity

    scopes = [s.strip() for s in (config.get("scopes") or []) if s and s.strip()]
    return {
        "token_url": credential_url_identity(config.get("token_url")),
        "client_id": (config.get("client_id") or "").strip(),
        "scopes": sorted(scopes),
        "resource": (config.get("resource") or "").strip(),
    }


def _apply_backend_oauth_secret(
    bo: dict[str, Any],
    prior: dict[str, Any],
    client_secret: str | None,
    style: str,
    server_path: str,
) -> JSONResponse | None:
    """Set ``client_secret_encrypted`` on ``bo``, or return the 400 to send.

    A submitted secret is encrypted. A blank one keeps the stored ciphertext
    only while the client it was entered for is unchanged (same token URL by
    normalized identity, client_id, scopes and resource). A public client
    (style 'none') carries no secret.

    Args:
        bo: The new backend_oauth dict, filled in place.
        prior: The stored backend_oauth dict, or {}.
        client_secret: The secret from the request, or None/"".
        style: The validated token_auth_style.
        server_path: The server path, for the log line.

    Returns:
        None when ``bo`` is complete, or the JSONResponse to return.
    """
    from ..utils.credential_encryption import encrypt_credential

    if client_secret:
        bo["client_secret_encrypted"] = encrypt_credential(client_secret)
        return None
    if style == "none":
        return None
    prior_secret = prior.get("client_secret_encrypted")
    if not prior_secret:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Missing client_secret",
                "reason": "client_secret is required unless token_auth_style is 'none'",
            },
        )
    before = _backend_oauth_binding(prior)
    after = _backend_oauth_binding(bo)
    changed: list[str] = []
    for field in BACKEND_OAUTH_SECRET_BINDING_FIELDS:
        if before[field] != after[field]:
            changed.append(field)
    if changed:
        # Name the server only: the configs compared here also hold the client
        # secret, so nothing derived from them is logged. The response names
        # the changed fields for the caller.
        logger.info(
            f"Refused to keep the stored backend OAuth secret for '{server_path}': "
            "the client changed"
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": "client_secret required",
                "reason": (
                    f"{', '.join(changed)} changed. Send client_secret again: a stored "
                    "secret is kept only while token_url, client_id, scopes and "
                    "resource are unchanged."
                ),
            },
        )
    bo["client_secret_encrypted"] = prior_secret
    return None


def _backend_oauth_view(server: dict) -> dict:
    """Non-secret projection of a server's backend OAuth config for GET."""
    bo = server.get("backend_oauth") or {}
    return {
        "configured": server.get("auth_scheme") == "oauth" and bool(bo),
        "token_url": bo.get("token_url", ""),
        "client_id": bo.get("client_id", ""),
        "scopes": bo.get("scopes", []),
        "token_auth_style": bo.get("token_auth_style", "post_body"),
        "resource": bo.get("resource"),
        "has_client_secret": bool(bo.get("client_secret_encrypted")),
        "updated_at": bo.get("updated_at"),
    }


@router.get("/servers/{server_path:path}/oauth-config")
async def get_server_oauth_config(
    request: Request,
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Return the non-secret backend OAuth (client_credentials) config for a server."""
    set_audit_action(
        request,
        "read",
        "server_credential",
        resource_id=server_path,
        description=f"Read backend OAuth config for server {server_path}",
    )
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    if not existing_server:
        return JSONResponse(status_code=404, content={"error": "Server not found"})
    _check_server_permission(
        "modify", existing_server.get("server_name", server_path), user_context
    )
    # Ownership guard, matching the mutating routes: a modify_service grant
    # alone, which an operator can delegate to non-owners, is not sufficient to
    # read another owner's backend credential config (token_url, client_id and
    # the custom authorize/token endpoints). Fails closed when ownership cannot
    # be established.
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        return JSONResponse(
            status_code=403, content={"error": "Only the server owner or an admin may view this"}
        )
    return JSONResponse(status_code=200, content=_backend_oauth_view(existing_server))


@router.put("/servers/{server_path:path}/oauth-config")
async def put_server_oauth_config(
    request: Request,
    server_path: str,
    body: OAuthBackendConfigRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Configure REGISTRY-SELF backend OAuth (client_credentials) for a server.

    Sets ``auth_scheme = "oauth"`` and stores ``backend_oauth`` (token_url,
    client_id, encrypted client_secret, scopes, token_auth_style, resource). The
    registry uses this token to authenticate its OWN health checks and tool
    discovery against an OAuth-backed MCP server. Owner-or-admin only; CSRF
    protected. ``client_secret`` blank on edit keeps the stored one only while
    token_url, client_id, scopes and resource are unchanged; otherwise the
    request gets 400.
    """
    from ..core.backend_oauth import invalidate as invalidate_backend_oauth

    set_audit_action(
        request,
        "update",
        "server_credential",
        resource_id=server_path,
        description=f"Configure backend OAuth for server {server_path}",
    )
    username = user_context.get("username", "unknown")

    if not server_path.startswith("/"):
        server_path = "/" + server_path

    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    _refuse_openapi_managed(existing_server, "change the OAuth configuration of")
    if not existing_server:
        return JSONResponse(status_code=404, content={"error": "Server not found"})

    # Same authorization as the auth-credential PATCH: rewriting the upstream
    # credential can hijack the connection, so require modify + owner-or-admin.
    _check_server_permission(
        "modify", existing_server.get("server_name", server_path), user_context
    )
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        return JSONResponse(
            status_code=403,
            content={
                "error": "Not authorized",
                "reason": "You can only modify servers you registered",
            },
        )

    # Local (stdio) servers have no HTTP endpoint the registry authenticates to.
    if existing_server.get("deployment") == "local":
        return JSONResponse(
            status_code=400,
            content={"error": "Backend OAuth is not applicable to local servers"},
        )

    style = (body.token_auth_style or "post_body").strip()
    if style not in ("post_body", "basic_header", "none"):
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid token_auth_style", "reason": "post_body|basic_header|none"},
        )
    if not body.token_url.strip() or not body.client_id.strip():
        return JSONResponse(
            status_code=400,
            content={"error": "token_url and client_id are required"},
        )
    from ..exceptions import UrlValidationError
    from ..utils.url_guard import CREDENTIALED_OAUTH_PROFILE, validate_url

    # Validate the token endpoint at CONFIG time with the same profile the request will
    # actually be made under. `_post_token` runs CREDENTIALED_OAUTH_PROFILE at use, so
    # a plain-HTTP or private-host token_url is already refused there -- but silently,
    # as a generic "token endpoint blocked by security policy" in a health-cycle log,
    # long after the operator got a 200 here. The sibling discovery config validates
    # the equivalent field eagerly; this one should too. resolve=False for the same
    # reason it does: a DNS-less check keeps config-time validation deterministic.
    try:
        validate_url(
            body.token_url.strip(),
            profile=CREDENTIALED_OAUTH_PROFILE,
            require_https=True,
            resolve=False,
        )
    except UrlValidationError as exc:
        return JSONResponse(
            status_code=400,
            content={"error": "token_url rejected", "reason": str(exc)},
        )

    prior = existing_server.get("backend_oauth") or {}
    bo: dict = {
        "token_url": body.token_url.strip(),
        "client_id": body.client_id.strip(),
        "scopes": [s.strip() for s in (body.scopes or []) if s.strip()],
        "token_auth_style": style,
        "scope_separator": body.scope_separator or " ",
        "resource": (body.resource or None),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    # client_secret is write-only: a submitted value is encrypted; blank keeps
    # the stored ciphertext only while the client it belongs to is unchanged;
    # a public client (style 'none') carries no secret.
    error = _apply_backend_oauth_secret(
        bo=bo,
        prior=prior,
        client_secret=body.client_secret,
        style=style,
        server_path=server_path,
    )
    if error is not None:
        return error

    existing_server["auth_scheme"] = "oauth"
    existing_server["backend_oauth"] = bo
    # These two must genuinely GO, not merely be absent from the in-memory dict:
    # update_server issues {"$set": doc}, a partial merge, so popping a key leaves the
    # stored value untouched. Popping alone would leave the encrypted static
    # credential in the record -- so switching the scheme back to bearer later, with a
    # blank credential field, silently reactivates a token the operator believes they
    # revoked -- and would leave a stale auth_header_name (e.g. 'X-API-Key') for the
    # api_key branch to reuse. Pop for the in-memory view returned below, then $unset
    # for the record.
    removed_fields = ["auth_header_name", "auth_credential_encrypted"]
    for field in removed_fields:
        existing_server.pop(field, None)
    existing_server["credential_updated_at"] = datetime.now(UTC).isoformat()

    success = await server_service.update_server(server_path, existing_server)
    if not success:
        return JSONResponse(status_code=500, content={"error": "Update failed"})
    await server_service.remove_server_fields(server_path, removed_fields)

    invalidate_backend_oauth(server_path)
    logger.info(f"Backend OAuth configured for '{server_path}' by user '{username}'")
    return JSONResponse(status_code=200, content=_backend_oauth_view(existing_server))


def _oauth_discovery_view(server: dict) -> dict:
    """Non-secret projection of a server's backend-auth discovery-identity config."""
    disc = server.get("oauth_discovery") or {}
    oauth = disc.get("oauth") or {}
    return {
        "enabled": bool(disc.get("enabled")),
        "auth_method": disc.get("auth_method", ""),
        # The designated principal's OIDC sub (disc["user_id"]) is deliberately
        # NOT projected: it is a vault-address component and no client needs it.
        # `designated_by` already names the identity for display purposes.
        #
        # "designated", NOT "connected": this flag is set when PUT /oauth-discovery
        # records a principal, which happens BEFORE that principal completes consent
        # via /oauth2/egress/connect?purpose=discovery. A designated identity with no
        # vaulted token yields a borrow of None, so callers must not read this as
        # "discovery will authenticate".
        "identity_designated": bool(disc.get("user_id")),
        "designated_by": disc.get("designated_by"),
        "designated_at": disc.get("designated_at"),
        # Whether this server's own discovery OAuth provider config is present
        # (needed for the connect + borrow to resolve a token).
        "oauth_configured": bool(oauth.get("provider")),
        "provider": oauth.get("provider"),
        "scopes": oauth.get("scopes", []),
        "custom_authorize_url": oauth.get("custom_authorize_url"),
        "custom_token_url": oauth.get("custom_token_url"),
        "custom_scope_separator": oauth.get("custom_scope_separator"),
        "custom_token_auth_style": oauth.get("custom_token_auth_style"),
        "custom_resource": oauth.get("custom_resource"),
        "expected_issuer": oauth.get("expected_issuer"),
    }


@router.get("/servers/{server_path:path}/oauth-discovery")
async def get_server_oauth_discovery(
    request: Request,
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Return the designated discovery-identity config for a server (non-secret)."""
    set_audit_action(
        request,
        "read",
        "server_credential",
        resource_id=server_path,
        description=f"Read discovery identity for server {server_path}",
    )
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    if not existing_server:
        return JSONResponse(status_code=404, content={"error": "Server not found"})
    _check_server_permission(
        "modify", existing_server.get("server_name", server_path), user_context
    )
    # Ownership guard, matching the mutating routes: a modify_service grant
    # alone is not sufficient. This view names the human identity the registry
    # borrows (designated_by) and its vault principal, so it must not be
    # readable by anyone but the owner or an admin.
    # Fails closed when ownership cannot be established.
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        return JSONResponse(
            status_code=403, content={"error": "Only the server owner or an admin may view this"}
        )
    return JSONResponse(status_code=200, content=_oauth_discovery_view(existing_server))


@router.put("/servers/{server_path:path}/oauth-discovery")
async def put_server_oauth_discovery(
    request: Request,
    server_path: str,
    body: OAuthDiscoveryConfigRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Configure backend-auth OAuth 2.1 discovery on a server and designate the
    CALLER as the borrowed identity.

    REQUIRES the egress feature (``EGRESS_AUTH_ENABLED``). Discovery uses its own
    provider config under ``oauth_discovery.oauth`` rather than ``egress_oauth``,
    but it borrows from the per-user OAuth VAULT and the consent that fills that
    vault is served by the egress OAuth facade -- which the app only mounts under
    the same flag. Accepting a designation the deployment can never honour would
    just store config that silently never authenticates, so this fails closed.

    Stores the server's OWN provider config under ``oauth_discovery.oauth`` and
    records the caller's canonical vault principal. The admin then connects once
    via ``/oauth2/egress/connect?server=<path>&purpose=discovery``; the registry
    borrows that vaulted token for its OWN headless health/discovery calls.
    Owner-or-admin only; CSRF protected. ``client_secret`` blank keeps the stored
    one only while provider, client_id and the authorize and token URLs are
    unchanged; otherwise the request gets 400.
    An existing designation is preserved -- see below.
    """
    from ..egress_auth.service import vault_principal
    from .egress_auth_routes import (
        build_discovery_dcr_config,
        build_oauth_provider_config,
        provider_requires_dcr,
    )

    set_audit_action(
        request,
        "update",
        "server_credential",
        resource_id=server_path,
        description=f"Configure OAuth discovery identity for server {server_path}",
    )
    if not settings.egress_auth_enabled:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Egress auth feature is disabled",
                "reason": (
                    "OAuth 2.1 discovery borrows a vaulted per-user token, so it "
                    "requires EGRESS_AUTH_ENABLED=true. Enable the egress feature "
                    "to designate a discovery identity."
                ),
            },
        )
    username = user_context.get("username", "unknown")

    if not server_path.startswith("/"):
        server_path = "/" + server_path
    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    _refuse_openapi_managed(existing_server, "change the OAuth configuration of")
    if not existing_server:
        return JSONResponse(status_code=404, content={"error": "Server not found"})

    _check_server_permission(
        "modify", existing_server.get("server_name", server_path), user_context
    )
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        return JSONResponse(
            status_code=403,
            content={
                "error": "Not authorized",
                "reason": "You can only modify servers you registered",
            },
        )

    # Local (stdio) servers short-circuit before the backend-OAuth resolver runs, so a
    # discovery identity on one can never be read. Reject rather than store config the
    # deployment cannot honour -- same rule, and the same reason, as the sibling
    # PUT /oauth-config.
    if existing_server.get("deployment") == "local":
        return JSONResponse(
            status_code=400,
            content={"error": "OAuth 2.1 discovery is not applicable to local servers"},
        )

    # Record the caller's vault principal. Must match what the consent
    # (/oauth2/egress/connect?purpose=discovery) and vend paths key on:
    # canonical auth_method + the auth-server's egress_user (vault_principal).
    #
    # CANONICAL. Every vault write folds per-user IdP method names (keycloak, jwt,
    # self_signed, ...) into the single `oauth2` bucket so consent-write and vend-read
    # agree. A browser caller already reports `oauth2`, but a bearer/IdP-JWT caller
    # carries the raw claim straight through -- storing that verbatim designates an
    # address the vault can never hold, so the borrow always misses, and the
    # principal-mismatch guard on the consent route then refuses the browser consent
    # that would have fixed it. Designating over the API must land in the same bucket
    # the consent will write to.
    principal = vault_principal(user_context)
    if principal is None:
        return JSONResponse(
            status_code=403,
            content={
                "error": "Not a per-user identity",
                "reason": "Only a per-user (e.g. oauth2) principal can be a discovery identity",
            },
        )
    auth_method, user_id = principal

    # Build (validate + encrypt) this server's OWN discovery OAuth provider config,
    # self-contained under Backend Auth with no egress_oauth dependency. A blank
    # client_secret keeps the stored ciphertext only while the client it belongs
    # to is unchanged (edit); otherwise the builder refuses with 400.
    prior = (existing_server.get("oauth_discovery") or {}).get("oauth") or {}
    if provider_requires_dcr(body.provider):
        # No client can be typed in for a DCR provider: reuse the one the server's
        # per-user egress save registered (same callback URL), or refuse with 400.
        oauth_cfg = build_discovery_dcr_config(
            server=existing_server,
            provider=body.provider,
            scopes=body.scopes,
            expected_issuer=body.expected_issuer,
        )
    else:
        oauth_cfg = build_oauth_provider_config(
            provider=body.provider,
            client_id=body.client_id,
            client_secret=body.client_secret,
            scopes=body.scopes,
            custom_authorize_url=body.custom_authorize_url,
            custom_token_url=body.custom_token_url,
            custom_scope_separator=body.custom_scope_separator,
            custom_token_auth_style=body.custom_token_auth_style,
            custom_resource=body.custom_resource,
            expected_issuer=body.expected_issuer,
            prior_config=prior,
        )
    oauth_cfg["updated_at"] = datetime.now(UTC).isoformat()

    # Preserve an EXISTING designation. This endpoint both configures the provider
    # and designates an identity, but the two are different concerns and a caller
    # editing the former must not silently steal the latter: the frontend PUTs this
    # on every server save, so without this an owner-or-admin fixing a description
    # typo would move the designation from whoever consented to themselves. The
    # borrow addresses the vault by (auth_method, user_id, provider, server_path),
    # so the re-pointed principal has no vaulted token, get_valid_token returns
    # None, and discovery degrades to unauthenticated with no operator-visible
    # signal. To hand the designation over deliberately, DELETE then PUT.
    prior_disc = existing_server.get("oauth_discovery") or {}
    prior_auth_method = prior_disc.get("auth_method") or ""
    prior_user_id = prior_disc.get("user_id") or ""
    # EITHER field present means a prior designation exists. Requiring both fails
    # UNSAFELY on a half-written record -- exactly where a silent takeover is hardest
    # to notice -- so treat a partial designation as one to protect, not to ignore.
    has_prior = bool(prior_auth_method or prior_user_id)
    is_same_principal = prior_auth_method == auth_method and prior_user_id == user_id
    keep_prior = has_prior and not is_same_principal

    if keep_prior:
        # The designation survives, so the credential it is bound to must too. The
        # vaulted token records the client_id it was minted under, and the vend
        # refuses a mismatch -- so letting a non-designee re-point provider/client_id
        # here would strand admin A's token behind a config it no longer matches,
        # degrading discovery to unauthenticated with no signal. That is the same end
        # state the designation guard above exists to prevent, reached by the other
        # field. Refuse; the operator can DELETE then PUT to reconfigure and
        # re-designate together.
        prior_oauth = prior_disc.get("oauth") or {}
        changed = [
            field
            # custom_token_url too: the vend enforces bound_token_url and returns None
            # on a mismatch, exactly as it does for client_id, so re-pointing it
            # strands the designee's credential identically.
            for field in ("provider", "client_id", "custom_token_url")
            if (prior_oauth.get(field) or "") != (oauth_cfg.get(field) or "")
        ]
        if changed:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "Would strand the designated identity's credential",
                    "reason": (
                        f"{', '.join(changed)} differs from the configuration "
                        f"'{prior_disc.get('designated_by')}' consented to, and their "
                        f"vaulted token is bound to the old client. DELETE this "
                        f"discovery config and PUT it again to reconfigure and "
                        f"re-designate together."
                    ),
                },
            )
        designation = {
            "auth_method": prior_auth_method,
            "user_id": prior_user_id,
            "designated_by": prior_disc.get("designated_by"),
            "designated_at": prior_disc.get("designated_at"),
        }
    elif is_same_principal and has_prior:
        # The designee re-saving is not a (re-)designation, so preserve the original
        # timestamp: designated_at records WHEN the identity was designated, and
        # refreshing it on every unrelated save destroys that.
        designation = {
            "auth_method": auth_method,
            "user_id": user_id,
            "designated_by": prior_disc.get("designated_by") or username,
            "designated_at": prior_disc.get("designated_at") or datetime.now(UTC).isoformat(),
        }
    else:
        designation = {
            "auth_method": auth_method,
            "user_id": user_id,
            "designated_by": username,
            "designated_at": datetime.now(UTC).isoformat(),
        }

    existing_server["oauth_discovery"] = {
        "enabled": True,
        "oauth": oauth_cfg,
        **designation,
    }
    success = await server_service.update_server(server_path, existing_server)
    if not success:
        return JSONResponse(status_code=500, content={"error": "Update failed"})
    from ..core.backend_oauth import invalidate as invalidate_backend_oauth

    invalidate_backend_oauth(server_path)
    if keep_prior:
        logger.info(
            f"OAuth discovery config updated for '{server_path}' by '{username}'; kept the "
            f"existing designation ('{designation.get('designated_by')}') -- DELETE then PUT "
            f"to take it over"
        )
    else:
        logger.info(
            f"OAuth discovery configured + identity designated for '{server_path}' by '{username}'"
        )
    return JSONResponse(status_code=200, content=_oauth_discovery_view(existing_server))


@router.delete("/servers/{server_path:path}/oauth-discovery")
async def delete_server_oauth_discovery(
    request: Request,
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Clear the discovery-identity designation AND revoke the token it vaulted."""
    set_audit_action(
        request,
        "delete",
        "server_credential",
        resource_id=server_path,
        description=f"Clear OAuth discovery identity for server {server_path}",
    )
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    existing_server = await server_service.get_server_info(server_path, include_credentials=True)
    _refuse_openapi_managed(existing_server, "change the OAuth configuration of")
    if not existing_server:
        return JSONResponse(status_code=404, content={"error": "Server not found"})
    _check_server_permission(
        "modify", existing_server.get("server_name", server_path), user_context
    )
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        return JSONResponse(status_code=403, content={"error": "Not authorized"})

    # Capture the designation BEFORE clearing it: it is the only record of which vault
    # address holds the borrowed token. Dropping the designation without this leaves a
    # live delegated credential for a real person with no way to reach it -- discovery
    # entries are deliberately absent from that user's Connected Accounts, so they
    # cannot self-service it either.
    prior_disc = existing_server.get("oauth_discovery") or {}
    existing_server["oauth_discovery"] = None
    success = await server_service.update_server(server_path, existing_server)
    if not success:
        return JSONResponse(status_code=500, content={"error": "Update failed"})
    from ..services.discovery_credential import revoke_discovery_credential

    await revoke_discovery_credential(server_path, prior_disc)
    # Drop any cached tier-1 token for this server so discovery stops presenting the
    # identity we just revoked, rather than serving it until the entry ages out.
    from ..core.backend_oauth import invalidate as invalidate_backend_oauth

    invalidate_backend_oauth(server_path)
    return JSONResponse(status_code=200, content=_oauth_discovery_view(existing_server))


@router.post("/servers/toggle")
async def toggle_service_api(
    request: Request,
    path: Annotated[str, Form()],
    new_state: Annotated[bool, Form()],
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Toggle a service's enabled/disabled state via JWT authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/toggle
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `path` (required): Service path
    - `new_state` (required): New state (true=enabled, false=disabled)

    **Response:**
    Returns the updated service status.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/toggle \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "path=/myservice" \\
      -F "new_state=true"
    ```
    """
    from ..health.service import health_service

    # Set audit action for server toggle
    set_audit_action(
        request, "toggle", "server", resource_id=path, description=f"Toggle server to {new_state}"
    )

    logger.info(
        f"API toggle service request from user '{user_context.get('username')}' for path '{path}' to {new_state}"
    )

    # Normalize path
    if not path.startswith("/"):
        path = "/" + path

    # Check if server exists
    server_info = await server_service.get_server_info(path)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not registered")

    # Authorization: mirror the legacy UI toggle route (toggle_service_route).
    # Require the toggle_service UI permission for this service, then a
    # per-server access check for non-admin callers.

    service_name = server_info["server_name"]

    if not user_has_asset_permission("server", "toggle", service_name, user_context):
        logger.warning(
            f"User '{user_context.get('username')}' attempted to toggle "
            f"'{service_name}' without toggle_service permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have permission to toggle {service_name}",
        )

    if not user_context.get("is_admin"):
        if not await server_service.user_can_access_server_path(
            path, user_context.get("accessible_servers", [])
        ):
            logger.warning(
                f"User '{user_context.get('username')}' attempted to toggle '{path}' without access"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    _require_server_owner_or_admin(server_info, user_context, "toggle")

    # Toggle the service
    success = await server_service.toggle_service(path, new_state)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to toggle service")

    logger.info(
        f"Toggled '{server_info['server_name']}' ({path}) to {new_state} by user '{user_context.get('username')}'"
    )

    # If enabling, perform immediate health check. Use health_status to avoid
    # shadowing fastapi.status (imported at module level).
    health_status = "disabled"
    last_checked_iso = None
    if new_state:
        logger.info(f"Performing immediate health check for {path} upon toggle ON...")
        try:
            (
                health_status,
                last_checked_dt,
            ) = await health_service.perform_immediate_health_check(path)
            last_checked_iso = last_checked_dt.isoformat() if last_checked_dt else None
            logger.info(f"Immediate health check for {path} completed. Status: {health_status}")
        except Exception as e:
            logger.error(f"ERROR during immediate health check for {path}: {e}")
            health_status = f"error: immediate check failed ({type(e).__name__})"
    else:
        # When disabling, set status to disabled
        health_status = "disabled"
        logger.info(f"Service {path} toggled OFF. Status set to disabled.")

    # Update DocumentDB search index with new enabled state
    from ..repositories.factory import get_search_repository

    search_repo = get_search_repository()
    await search_repo.index_server(path, server_info, new_state)

    # Flush nginx config immediately (toggle must take effect before response)
    from ..core.nginx_service import nginx_reload_scheduler

    nginx_reload_scheduler.mark_dirty()
    await nginx_reload_scheduler.flush_now()

    # Broadcast health status update to WebSocket clients
    await health_service.broadcast_health_update(path)

    return JSONResponse(
        status_code=200,
        content={
            "message": f"Toggle request for {path} processed.",
            "service_path": path,
            "new_enabled_state": new_state,
            "status": health_status,
            "last_checked_iso": last_checked_iso,
            "num_tools": server_info.get("num_tools", 0),
        },
    )


@router.post("/servers/remove")
async def remove_service_api(
    request: Request,
    path: Annotated[str, Form()],
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Remove a service via JWT Bearer Token authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/remove
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `path` (required): Service path to remove

    **Response:**
    Returns confirmation of removal.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/remove \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "path=/myservice"
    ```
    """
    # Set audit action for server removal
    set_audit_action(
        request, "delete", "server", resource_id=path, description=f"Remove server at {path}"
    )

    logger.info(
        f"API remove service request from user '{user_context.get('username')}' for path '{path}'"
    )

    # Normalize path
    if not path.startswith("/"):
        path = "/" + path

    # Check if server exists
    server_info = await server_service.get_server_info(path)
    _refuse_openapi_managed(server_info, "remove")
    if not server_info:
        logger.warning(f"Service not found at path '{path}'")
        return JSONResponse(
            status_code=404,
            content={
                "error": "Service not found",
                "reason": f"No service registered at path '{path}'",
                "suggestion": "Check the service path and ensure it is registered",
            },
        )

    # Block deletion of federated (read-only) servers from peer registries
    sync_metadata = server_info.get("sync_metadata", {})
    if sync_metadata.get("is_federated") or sync_metadata.get("is_read_only"):
        source_peer = sync_metadata.get("source_peer_id", "unknown peer registry")
        logger.warning(
            f"User {user_context.get('username')} attempted to delete federated server {path} "
            f"from {source_peer}"
        )
        return JSONResponse(
            status_code=403,
            content={
                "error": "Cannot delete federated server",
                "reason": f"Server '{path}' is synced from {source_peer} and cannot be deleted locally",
                "suggestion": "Delete this server from its source registry, or remove the peer federation",
            },
        )

    # Fine-grained delete permission check (gateway already validated api.servers access).
    # Key the check on the stored server_name (matching every other mutation handler),
    # not the URL path token, so the trust key is consistent and cannot be satisfied by
    # a delete_service grant for a raw path string that differs from the server_name.
    if not user_context.get("is_admin", False):
        service_name = server_info["server_name"]
        if not user_has_asset_permission("server", "delete", service_name, user_context):
            logger.warning(
                f"User {user_context.get('username')} denied delete for server "
                f"'{service_name}' ({path})"
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": "Permission denied",
                    "reason": f"User does not have delete_service permission for '{service_name}'",
                },
            )

        # Ownership guard: deleting a server tears down its routing and scopes,
        # so only the original owner (registered_by) or an admin may do it --
        # matching PUT /servers/{path} and PATCH .../auth-credential. Permission
        # AND ownership are both required (defense in depth) so the whole
        # mutation family is consistent; a delete_service grant alone is not
        # sufficient. Fails closed when ownership cannot be established
        # (missing registered_by -> deny for a non-admin).
        if server_info.get("registered_by") != user_context.get("username"):
            logger.warning(
                f"User {user_context.get('username')} attempted to delete server "
                f"'{service_name}' ({path}) owned by {server_info.get('registered_by')}"
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": "Not authorized",
                    "reason": "You can only delete servers you registered",
                },
            )

    # Remove the server
    success = await server_service.remove_server(path)

    if not success:
        logger.warning(f"Failed to remove service at path '{path}'")
        return JSONResponse(
            status_code=500,
            content={
                "error": "Service removal failed",
                "reason": f"Failed to remove service at path '{path}'",
                "suggestion": "Check server logs for detailed error information",
            },
        )

    # Search, nginx, scopes, webhook: shared with OpenAPI MCP servers (issue #2022).
    from ..services.server_lifecycle import clean_up_removed_server

    await clean_up_removed_server(path, server_info, user_context.get("username"))

    return JSONResponse(
        status_code=200,
        content={"message": "Service removed successfully", "path": path},
    )


# IMPORTANT: Specific routes with path suffixes (/health, /rate, /rating, /toggle)
# must come BEFORE catch-all /servers/ routes to prevent FastAPI from matching them incorrectly


@router.get("/servers/health")
async def healthcheck_api(
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    Get health status for the servers the caller can list (External API).

    Lists the same servers as GET /api/servers. Admins and view_all holders get
    every server.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Response:**
    Returns health status for the servers the caller can list.

    **Example:**
    ```bash
    curl -X GET https://registry.example.com/api/servers/health \\
      -H "Authorization: Bearer $JWT_TOKEN"
    ```
    """
    from ..health.service import health_service

    logger.info(
        f"API healthcheck request from user '{user_context.get('username') if user_context else 'unknown'}'"
    )

    list_access = server_list_access(user_context, honor_view_all=True)
    try:
        all_health = await health_service.get_all_health_status()
        health_data = list_access.filter_paths(all_health)
        logger.info(f"Returning health status for {len(health_data)} of {len(all_health)} servers")

        return JSONResponse(status_code=200, content=health_data)

    except Exception as e:
        logger.exception("Failed to retrieve health status")
        raise HTTPException(status_code=500, detail="Failed to retrieve health status")


@router.post("/servers/groups/add")
async def add_server_to_groups_api(
    request: Request,
    server_name: Annotated[str, Form()],
    group_names: Annotated[str, Form()],
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Add a service to scope groups via JWT authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/add-to-groups
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `server_name` (required): Service name
    - `group_names` (required): Comma-separated list of group names

    **Response:**
    Returns confirmation of group assignment.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/groups/add \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "server_name=myservice" \\
      -F "group_names=admin,developers"
    ```
    """
    # Mapping servers into scope groups changes access control, so it is admin-only.
    _require_admin(user_context)

    logger.info(
        f"API add to groups request from user '{user_context.get('username')}' for server '{server_name}'"
    )

    # Call the shared implementation
    return await _add_server_to_groups_impl(server_name, group_names)


@router.post("/servers/groups/remove")
async def remove_server_from_groups_api(
    request: Request,
    server_name: Annotated[str, Form()],
    group_names: Annotated[str, Form()],
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Remove a service from scope groups via JWT authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/remove-from-groups
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `server_name` (required): Service name
    - `group_names` (required): Comma-separated list of group names to remove

    **Response:**
    Returns confirmation of removal from groups.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/groups/remove \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "server_name=myservice" \\
      -F "group_names=developers"
    ```
    """
    # Removing servers from scope groups changes access control, so it is admin-only.
    _require_admin(user_context)

    logger.info(
        f"API remove from groups request from user '{user_context.get('username')}' for server '{server_name}'"
    )

    # Call the shared implementation
    return await _remove_server_from_groups_impl(server_name, group_names)


async def _create_group_impl(
    group_name: str,
    description: str = "",
    create_in_idp: bool = False,
) -> JSONResponse:
    """
    Internal implementation for group creation.

    This function contains the business logic for creating a group
    and can be called from both Basic Auth and JWT endpoints.
    """
    from ..services.scope_service import create_group
    from ..utils.iam_manager import get_iam_manager

    # Validate group name
    if not group_name or not group_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Group name is required"
        )

    try:
        # Create in IdP first if requested
        idp_created = False
        if create_in_idp:
            try:
                iam_manager = get_iam_manager()
                # Check if group already exists in IdP
                existing_groups = await iam_manager.list_groups()
                group_exists = any(
                    g.get("name", "").lower() == group_name.lower() for g in existing_groups
                )
                if group_exists:
                    logger.warning(f"Group '{group_name}' already exists in IdP")
                else:
                    await iam_manager.create_group(group_name, description)
                    idp_created = True
                    logger.info(f"Group '{group_name}' created in IdP")
            except Exception as e:
                logger.exception("Failed to create group in IdP")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to create group in IdP",
                )

        # Create in scopes (file or OpenSearch based on STORAGE_BACKEND)
        scopes_success = await create_group(group_name, description)

        if scopes_success:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Group successfully created",
                    "group_name": group_name,
                    "created_in_idp": idp_created,
                    "created_in_scopes": True,
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to create group in scopes (may already exist)",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error creating group '{group_name}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/servers/groups/create")
async def create_group_api(
    request: Request,
    group_name: Annotated[str, Form()],
    description: Annotated[str, Form()] = "",
    create_in_idp: Annotated[bool, Form()] = False,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Create a new scope group via JWT authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/create-group
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `group_name` (required): Name of the new group
    - `description` (optional): Group description
    - `create_in_idp` (optional): Whether to create in IdP (default: false)

    **Response:**
    Returns confirmation of group creation.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/groups/create \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "group_name=new-team" \\
      -F "description=Team for new project" \\
      -F "create_in_idp=true"
    ```
    """
    # Creating scope groups is an access-control change, so it is admin-only.
    _require_admin(user_context)

    logger.info(
        f"API create group request from user '{user_context.get('username')}' for group '{group_name}'"
    )

    # Call the shared implementation
    return await _create_group_impl(group_name, description, create_in_idp)


async def _delete_group_impl(
    group_name: str,
    delete_from_idp: bool = True,
    force: bool = False,
) -> JSONResponse:
    """
    Internal implementation for group deletion.

    This function contains the business logic for deleting a group
    and can be called from both Basic Auth and JWT endpoints.
    Uses the IAMManager abstraction to support any identity provider.
    """
    from ..services.scope_service import delete_group
    from ..utils.iam_manager import get_iam_manager

    # Validate group name
    if not group_name or not group_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Group name is required"
        )

    # Prevent deletion of system groups unless force=True
    if not force:
        system_groups = [
            "UI-Scopes",
            "group_mappings",
            "mcp-registry-admin",
            "mcp-registry-user",
            "mcp-registry-developer",
            "mcp-registry-operator",
        ]

        if group_name in system_groups:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Cannot delete system group '{group_name}'. Use force=true to override.",
            )

    # Applies with force=true too: force overrides the system-group list, not
    # the last-admin guard.
    try:
        await admin_safety.assert_scope_delete_keeps_an_admin(
            group_name, idp_group_removed=delete_from_idp
        )
    except AdminSafetyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    try:
        # Delete from scopes (file or OpenSearch)
        scopes_success = await delete_group(group_name, remove_from_mappings=True)

        if not scopes_success:
            logger.warning(f"Group '{group_name}' not found in scopes or deletion failed")

        # Delete from identity provider if requested
        idp_deleted = False
        if delete_from_idp:
            try:
                iam = get_iam_manager()
                if await iam.group_exists(group_name):
                    await iam.delete_group(group_name)
                    idp_deleted = True
                    logger.info(f"Group '{group_name}' deleted from identity provider")
                else:
                    logger.warning(f"Group '{group_name}' not found in identity provider")
            except Exception as e:
                logger.error(f"Failed to delete group from identity provider: {e}")
                # Continue anyway - scopes deletion might have succeeded

        if scopes_success or idp_deleted:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Group deletion completed",
                    "group_name": group_name,
                    "deleted_from_keycloak": idp_deleted,
                    "deleted_from_scopes": scopes_success,
                },
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found in either identity provider or scopes",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error deleting group '{group_name}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/servers/groups/delete")
async def delete_group_api(
    request: Request,
    group_name: Annotated[str, Form()],
    delete_from_keycloak: Annotated[bool, Form()] = True,
    force: Annotated[bool, Form()] = False,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Delete a scope group via JWT authentication (External API).

    This endpoint provides the same functionality as POST /api/internal/delete-group
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request body (form data):**
    - `group_name` (required): Name of the group to delete
    - `delete_from_keycloak` (optional): Whether to delete from Keycloak (default: true)
    - `force` (optional): Force deletion of system groups (default: false)

    **Response:**
    Returns confirmation of group deletion.

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/groups/delete \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -F "group_name=old-team" \\
      -F "delete_from_keycloak=true" \\
      -F "force=false"
    ```
    """
    # Deleting scope groups is an access-control change, so it is admin-only.
    _require_admin(user_context)

    logger.info(
        f"API delete group request from user '{user_context.get('username')}' for group '{group_name}'"
    )

    # Call the shared implementation
    return await _delete_group_impl(group_name, delete_from_idp=delete_from_keycloak, force=force)


@router.get("/servers/groups")
async def list_groups_api(
    request: Request,
    include_keycloak: bool = True,
    include_scopes: bool = True,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    List all scope groups via JWT Bearer Token authentication (External API).

    This endpoint provides the same functionality as GET /api/internal/list-groups
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Response:**
    Returns a list of all groups and their synchronization status.

    **Example:**
    ```bash
    curl -X GET https://registry.example.com/api/servers/groups \\
      -H "Authorization: Bearer $JWT_TOKEN"
    ```
    """
    # The response exposes the full access-control model (server_access,
    # group_mappings, ui_permissions), including which groups confer admin, so
    # it is admin-only — matching every write sibling and /internal/list-groups.
    _require_admin(user_context)

    logger.info(
        f"API list groups request from user '{user_context.get('username') if user_context else 'unknown'}'"
    )

    # Call the shared implementation
    return await _list_groups_impl(include_idp=include_keycloak, include_scopes=include_scopes)


@router.get("/servers/groups/{group_name}")
async def get_group_api(
    group_name: str,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    Get full details of a specific group via JWT Bearer Token authentication (External API).

    This endpoint retrieves complete information about a group including server_access,
    group_mappings, and ui_permissions from the scopes storage backend.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Response:**
    Returns complete group definition including:
    - scope_name: Name of the scope/group
    - scope_type: Type of scope (e.g., "server_scope")
    - description: Description of the group
    - server_access: List of server access definitions
    - group_mappings: List of group mappings
    - ui_permissions: UI permissions configuration
    - created_at: Creation timestamp
    - updated_at: Last update timestamp

    **Example:**
    ```bash
    curl -X GET https://registry.example.com/api/servers/groups/currenttime-users \\
      -H "Authorization: Bearer $JWT_TOKEN"
    ```
    """
    from ..services.scope_service import get_group

    # The response exposes the full group definition (server_access,
    # group_mappings, ui_permissions), so it is admin-only — matching the
    # list-groups sibling and every group write endpoint.
    _require_admin(user_context)

    logger.info(
        f"API get group request from user '{user_context.get('username') if user_context else 'unknown'}' "
        f"for group '{group_name}'"
    )

    try:
        group_data = await get_group(group_name)

        if not group_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Group '{group_name}' not found",
            )

        # Round-trip through json.dumps with default=str to convert
        # datetime objects from DocumentDB into ISO-format strings (#573).
        return JSONResponse(
            status_code=200,
            content=json.loads(json.dumps(group_data, default=str)),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting group {group_name}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/servers/groups/import")
async def import_group_definition(
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Import a complete group definition via JSON (External API).

    This endpoint accepts a complete group definition including all three document types
    (server_scope, group_mapping, ui_scope) and creates/updates them in the storage backend.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Request Body:**
    ```json
    {
      "scope_name": "group-name",
      "scope_type": "server_scope",
      "description": "Group description",
      "server_access": [
        {
          "server": "currenttime",
          "methods": ["initialize", "tools/list", "tools/call"],
          "tools": ["current_time_by_timezone"]
        }
      ],
      "group_mappings": ["group-name", "other-group"],
      "ui_permissions": {
        "list_service": ["currenttime", "mcpgw"],
        "list_agents": ["/code-reviewer"],
        "health_check_service": ["currenttime"]
      },
      "create_in_idp": true
    }
    ```

    **Required Fields:**
    - `scope_name`: Name of the scope/group

    **Optional Fields:**
    - `scope_type`: Type of scope (default: "server_scope")
    - `description`: Description of the group
    - `server_access`: List of server access definitions
    - `group_mappings`: List of group names this group maps to
    - `ui_permissions`: Dictionary of UI permissions
    - `create_in_idp`: Whether to create the group in IdP (default: true)

    **Example:**
    ```bash
    curl -X POST https://registry.example.com/api/servers/groups/import \\
      -H "Authorization: Bearer $JWT_TOKEN" \\
      -H "Content-Type: application/json" \\
      -d @group-definition.json
    ```
    """
    _require_admin(user_context)

    from ..services.scope_service import import_group
    from ..utils.iam_manager import get_iam_manager

    # Importing a group definition writes group_mappings and ui_permissions
    # (including privileged scopes like mcp-registry-admin), so it is admin-only.
    _require_admin(user_context)

    try:
        # Parse request body
        body = await request.json()

        # Required field
        scope_name = body.get("scope_name")
        if not scope_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="scope_name is required",
            )

        # Optional fields
        scope_type = body.get("scope_type", "server_scope")
        description = body.get("description", "")
        server_access = body.get("server_access")
        group_mappings = body.get("group_mappings")
        ui_permissions = body.get("ui_permissions")
        # Support both create_in_idp (new) and create_in_keycloak (legacy)
        create_in_idp = body.get("create_in_idp", body.get("create_in_keycloak", True))

        logger.info(
            f"API import group request from user '{user_context.get('username') if user_context else 'unknown'}' "
            f"for group '{scope_name}'"
        )

        # import_group replaces the whole document, so re-importing an
        # existing scope can strip its admin grant. When omitted, the stored
        # group_mappings default to [scope_name].
        try:
            await admin_safety.assert_scope_update_keeps_an_admin(
                scope_name,
                ui_permissions,
                group_mappings if group_mappings is not None else [scope_name],
            )
        except AdminSafetyError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        # Import group definition. This route is admin-only (see _require_admin
        # above); allow_privileged satisfies the service- and repository-layer
        # privileged-scope guards for legitimate admin imports.
        success = await import_group(
            scope_name=scope_name,
            scope_type=scope_type,
            description=description,
            server_access=server_access,
            group_mappings=group_mappings,
            ui_permissions=ui_permissions,
            allow_privileged=bool(user_context and user_context.get("is_admin")),
        )

        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to import group {scope_name}",
            )

        # Create in IdP if requested
        idp_created = False
        idp_group_id = None
        if create_in_idp:
            try:
                iam_manager = get_iam_manager()
                result = await iam_manager.create_group(scope_name, description)
                if result:
                    idp_created = True
                    idp_group_id = result.get("id")
                    logger.info(f"Created group {scope_name} in IdP with ID: {idp_group_id}")

                    # For Entra ID only: add group ID (GUID) to group_mappings
                    # Entra returns GUIDs in tokens, while Keycloak returns group names
                    # This ensures token group claims match scope group_mappings
                    auth_provider = os.environ.get("AUTH_PROVIDER", "keycloak").lower()
                    if auth_provider == "entra" and idp_group_id:
                        from ..services.scope_service import (
                            add_group_mapping_to_scope,
                        )

                        mapping_success = await add_group_mapping_to_scope(scope_name, idp_group_id)
                        if mapping_success:
                            logger.info(
                                f"Added Entra group ID {idp_group_id} to scope "
                                f"{scope_name} group_mappings"
                            )
                        else:
                            logger.warning(f"Failed to add Entra group ID to scope {scope_name}")
                else:
                    logger.warning(
                        f"Failed to create group {scope_name} in IdP (may already exist)"
                    )
            except Exception as e:
                logger.error(f"Error creating IdP group {scope_name}: {e}")

        # Trigger auth server reload
        from ..services.scope_service import trigger_auth_server_reload

        reload_success = await trigger_auth_server_reload()

        return JSONResponse(
            status_code=200,
            content={
                "message": f"Group {scope_name} imported successfully",
                "group_name": scope_name,
                "idp_created": idp_created,
                "auth_server_reloaded": reload_success,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error importing group definition")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@router.post("/servers/{path:path}/rate")
async def rate_server(
    request: Request,
    path: str,
    rating_request: RatingRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Save integer ratings to server."""
    # Set audit action for server rating
    set_audit_action(
        request,
        "rate",
        "server",
        resource_id=path,
        description=f"Rate server with {rating_request.rating}",
    )

    if not path.startswith("/"):
        path = "/" + path

    server_info = await server_service.get_server_info(path)
    # Try with trailing slash if not found (path normalization)
    if not server_info and not path.endswith("/"):
        path_with_slash = path + "/"
        server_info = await server_service.get_server_info(path_with_slash)
        if server_info:
            path = path_with_slash
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    # Use the actual path from the server (handles trailing slash normalization)
    actual_path = server_info.get("path", path)

    # For non-admin users, check if they have access to this specific server
    if not user_context["is_admin"]:
        if not await server_service.user_can_access_server_path(
            actual_path, user_context["accessible_servers"]
        ):
            logger.warning(
                f"User {user_context['username']} attempted to rate server {actual_path} without permission"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    try:
        avg_rating = await server_service.update_rating(
            actual_path, user_context["username"], rating_request.rating
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Unexpected error updating rating: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save rating",
        )

    return {
        "message": "Rating added successfully",
        "average_rating": avg_rating,
    }


@router.get("/servers/{path:path}/rating")
async def get_server_rating(
    path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Get server rating information."""
    if not path.startswith("/"):
        path = "/" + path

    server_info = await server_service.get_server_info(path)
    # Try with trailing slash if not found (path normalization)
    if not server_info and not path.endswith("/"):
        path_with_slash = path + "/"
        server_info = await server_service.get_server_info(path_with_slash)
        if server_info:
            path = path_with_slash
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    # For non-admin users, check if they have access to this specific server
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        if not await server_service.user_can_access_server_path(
            path, user_context["accessible_servers"]
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    return {
        "num_stars": server_info.get("num_stars", 0),
        "rating_details": server_info.get("rating_details", []),
    }


@router.get("/servers/{path:path}/security-scan")
async def get_server_security_scan(
    path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """
    Get security scan results for a server.

    Returns the latest security scan results for the specified server,
    including threat analysis, severity levels, and detailed findings.

    **Authentication:** JWT Bearer token or session cookie
    **Authorization:** Requires admin privileges or access to the server

    **Path Parameters:**
    - `path` (required): Server path (e.g., /cloudflare-docs)

    **Response:**
    Returns security scan results with analysis_results and tool_results.

    **Example:**
    ```bash
    curl -X GET http://localhost/api/servers/cloudflare-docs/security-scan \\
      --cookie-jar .cookies --cookie .cookies
    ```
    """
    if not path.startswith("/"):
        path = "/" + path

    # Check if server exists
    server_info = await server_service.get_server_info(path)
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    # Check user permissions
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        if not await server_service.user_can_access_server_path(
            path, user_context["accessible_servers"]
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Get scan results
    scan_result = await security_scanner_service.get_scan_result(path)
    if not scan_result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No security scan results found for server '{path}'. "
            "The server may not have been scanned yet.",
        )

    return redact_scan_result_for_non_admin(scan_result, user_context)


@router.post(
    "/servers/{path:path}/rescan",
    responses={409: {"description": "The server changed or a newer scan superseded this result."}},
)
async def rescan_server(
    path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Trigger a manual security scan for a server.

    Initiates a new security scan for the specified server and returns
    the results. This endpoint is useful for re-scanning servers after
    updates or for on-demand security assessments.

    **Authentication:** JWT Bearer token or session cookie
    **Authorization:** Requires admin privileges

    **Path Parameters:**
    - `path` (required): Server path (e.g., /cloudflare-docs)

    **Response:**
    Returns the newly generated security scan results.

    **Example:**
    ```bash
    curl -X POST http://localhost/api/servers/cloudflare-docs/rescan \\
      --cookie-jar .cookies --cookie .cookies
    ```
    """
    # Only admins can trigger manual scans
    if not user_context["is_admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only administrators can trigger security scans",
        )

    if not path.startswith("/"):
        path = "/" + path

    # Check if server exists (include credentials for authenticated scans)
    server_info = await server_service.get_server_info(path, include_credentials=True)
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    # Get server URL from server info
    server_url = server_info.get("proxy_pass_url")
    if not server_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Server '{path}' does not have a proxy_pass_url configured",
        )

    logger.info(
        f"Manual security scan requested by user={user_context.get('username')} server={path} endpoint={redact_url(server_url)}",
    )

    from ..exceptions import UrlValidationError

    # Read before scanning: the new result replaces it as the latest.
    previous_scan = await security_scanner_service.get_scan_result(path)

    try:
        held = route_scan_pending(server_info)
        try:
            headers_json = await _build_scan_auth_headers(server_info)
            scan_result = await security_scanner_service.scan_server(
                server_url=server_url,
                server_path=path,
                analyzers=None,
                api_key=None,
                headers=headers_json,
                timeout=None,
                mcp_endpoint=server_info.get("mcp_endpoint"),
                credential_expected=scan_credential_expected(server_info),
                persist=False,
            )
        except Exception as exc:
            if not held:
                raise
            scan_result = _registration_scan_error(path, server_url, exc)

        if held:
            # A manual scan can be the first verdict, so the registration
            # decision (including whole-server blocking) must run here too.
            disabled = await _finish_held_scan(path, server_info, scan_result, previous_scan or {})
            if disabled is None:
                raise HTTPException(status_code=409, detail="Server scan was superseded")
            auto_disabled = disabled
        else:
            current = await server_service.get_server_info(path)
            if (
                not current
                or route_scan_pending(current)
                or current.get("proxy_pass_url") != server_url
            ):
                raise HTTPException(status_code=409, detail="Server scan was superseded")
            await security_scanner_service.save_scan_result(scan_result)
            auto_disabled = False

        # Apply the per-tool block on rescan too, not just at registration.
        # Without this, enabling SECURITY_ALLOW_UNSAFE_SERVERS protects only
        # servers registered afterwards: an operator could enable it, rescan an
        # already-registered server the scanner flags HIGH, and still get no
        # block at all.
        #
        # Deliberately gated on allow_unsafe_servers alone. Reusing the full
        # registration decision here would also start applying the pre-existing
        # whole-server disable, which defaults ON, and would change rescan
        # behaviour for everyone. With the opt-in off, this branch does nothing
        # and rescan behaves exactly as before.
        rescan_config = security_scanner_service.get_scan_config()
        if not held and rescan_config.block_unsafe_servers and rescan_config.allow_unsafe_servers:
            if not scan_result.is_safe:
                # Same rule as registration: a scan that could not run is no
                # verdict, so it disables only under block_on_scan_failure.
                if scan_result.scan_failed and not rescan_config.block_on_scan_failure:
                    logger.warning(
                        f"Rescan of {path} could not complete; server and tool "
                        f"overrides left unchanged"
                    )
                else:
                    auto_disabled = await _apply_unsafe_scan_decision(
                        path,
                        server_info,
                        scan_result,
                        rescan_config,
                    )
            else:
                # A passing scan still has to reconcile, or a tool that stopped
                # being flagged keeps its auto-block forever. reconcile drops
                # scan-sourced entries that this scan did not reproduce and keeps
                # admin decisions. Deliberately NOT the decision helper: that
                # disables the server when nothing is blocked, which on a safe
                # scan would be backwards.
                cleared = await server_service.reconcile_security_blocks(
                    path, scan_result.raw_output
                )
                logger.info(
                    f"Server {path} passed rescan; reconciled tool blocks, "
                    f"{len(cleared)} override(s) remain"
                )

        if not held and scan_result.is_safe:
            await _clear_server_security_pending(path, previous_scan)

        # Return the scan result data
        return {
            "server_url": scan_result.server_url,
            "server_path": path,
            "auto_disabled": auto_disabled,
            "scan_timestamp": scan_result.scan_timestamp,
            "is_safe": scan_result.is_safe,
            "critical_issues": scan_result.critical_issues,
            "high_severity": scan_result.high_severity,
            "medium_severity": scan_result.medium_severity,
            "low_severity": scan_result.low_severity,
            "analyzers_used": scan_result.analyzers_used,
            "scan_failed": scan_result.scan_failed,
            "error_message": scan_result.error_message,
            "raw_output": scan_result.raw_output,
        }
    except HTTPException:
        raise
    except UrlValidationError as e:
        # The server endpoint is not a permitted scan target (e.g. it resolves to a
        # private/metadata address and is not allowlisted). That is a client/config
        # condition, not a server error -- surface it as 400, not 500.
        logger.warning(f"Manual security scan blocked by URL validation type={type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server endpoint is not a permitted scan target",
        )
    except Exception as e:
        logger.error(f"Manual security scan failed type={type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to scan server",
        )


@router.get("/servers/tools/{service_path:path}")
async def get_service_tools_api(
    service_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    Get tool list for a service via JWT Bearer Token authentication (External API).

    This endpoint provides the same functionality as GET /tools/{service_path}
    but uses modern JWT Bearer token authentication.

    **Authentication:** JWT Bearer token (via nginx X-User header)
    **Authorization:** Requires valid JWT token from auth system

    **Path Parameters:**
    - `service_path` (required): Service path (e.g., /myservice or /all for all services)

    **Response:**
    Returns the list of tools available on the service, filtered by user permissions.

    **Example:**
    ```bash
    curl -X GET https://registry.example.com/api/servers/tools/myservice \\
      -H "Authorization: Bearer $JWT_TOKEN"

    # Get tools from all accessible services
    curl -X GET https://registry.example.com/api/servers/tools/all \\
      -H "Authorization: Bearer $JWT_TOKEN"
    ```
    """
    logger.info(
        f"API get tools request from user '{user_context.get('username') if user_context else 'unknown'}' for path '{service_path}'"
    )

    # Call the existing get_service_tools function
    return await get_service_tools(service_path=service_path, user_context=user_context)


# ============================================================================
# Server Version Management Endpoints
# ============================================================================


class SetDefaultVersion(BaseModel):
    """Request model for setting default version."""

    version: str


@router.delete("/servers/{service_path:path}/versions/{version}")
async def remove_server_version(
    service_path: str,
    version: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Remove a version from a server.

    Args:
        service_path: Server path (URL encoded)
        version: Version to remove

    Returns:
        Success message
    """
    decoded_path = "/" + service_path if not service_path.startswith("/") else service_path

    # Authorization: removing a version mutates the server, so require the same
    # modify_service permission as PUT/PATCH /servers/{path}. nginx_proxied_auth
    # only authenticates; it does not authorize.
    existing_server = await server_service.get_server_info(decoded_path)
    _refuse_openapi_managed(existing_server, "change the versions of")
    if not existing_server:
        raise HTTPException(status_code=404, detail="Service path not registered")
    _check_server_permission(
        "modify",
        existing_server.get("server_name", decoded_path),
        user_context,
    )

    # Ownership guard: removing a version mutates another user's server and can
    # break its routing, so only the owner (registered_by) or an admin may do
    # it -- matching PUT /servers/{path}. A modify_service grant alone is not
    # sufficient. Fails closed when ownership cannot be established.
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        logger.warning(
            f"User {user_context.get('username')} attempted to remove version "
            f"{version} from server {decoded_path} owned by "
            f"{existing_server.get('registered_by')}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only modify servers you registered",
        )

    try:
        result = await server_service.remove_server_version(path=decoded_path, version=version)

        if result:
            return {
                "status": "success",
                "message": f"Version {version} removed from {decoded_path}",
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to remove version"
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.put("/servers/{service_path:path}/versions/default")
async def set_default_version(
    service_path: str,
    version_data: SetDefaultVersion,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """
    Set the default (latest) version for a server.

    Args:
        service_path: Server path (URL encoded)
        version_data: Contains version to set as default

    Returns:
        Success message
    """
    decoded_path = "/" + service_path if not service_path.startswith("/") else service_path

    # Authorization: changing the default version mutates the server, so require
    # the same modify_service permission as PUT/PATCH /servers/{path}.
    # nginx_proxied_auth only authenticates; it does not authorize.
    existing_server = await server_service.get_server_info(decoded_path)
    _refuse_openapi_managed(existing_server, "change the versions of")
    if not existing_server:
        raise HTTPException(status_code=404, detail="Service path not registered")
    _check_server_permission(
        "modify",
        existing_server.get("server_name", decoded_path),
        user_context,
    )

    # Ownership guard: changing the default version reroutes another user's
    # server, so only the owner (registered_by) or an admin may do it --
    # matching PUT /servers/{path}. A modify_service grant alone is not
    # sufficient. Fails closed when ownership cannot be established.
    if not user_context.get("is_admin") and existing_server.get(
        "registered_by"
    ) != user_context.get("username"):
        logger.warning(
            f"User {user_context.get('username')} attempted to set default "
            f"version for server {decoded_path} owned by "
            f"{existing_server.get('registered_by')}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only modify servers you registered",
        )

    try:
        result = await server_service.set_default_version(
            path=decoded_path, version=version_data.version
        )

        if result:
            return {
                "status": "success",
                "message": f"Default version set to {version_data.version} for {decoded_path}",
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to set default version",
            )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("/servers/{service_path:path}/versions")
async def get_server_versions(
    service_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)] = None,
):
    """
    Get all versions for a server.

    Args:
        service_path: Server path (URL encoded)

    Returns:
        Version information

    Non-admin callers must have access to the server (403 otherwise) and never
    receive the internal backend URLs in with-gateway mode — mirroring the
    authorization and redaction that ``GET /servers/{path}`` already enforces.
    """
    decoded_path = "/" + service_path if not service_path.startswith("/") else service_path

    # Resolve the server first, then authorize — mirroring GET /servers/{path}:
    # 404 for an unknown path, 403 for a real-but-inaccessible server. (The
    # 403-vs-404 split is the established contract across the native server read
    # endpoints; see FOLLOWUPS for the shared existence-oracle note.)
    server_info = await server_service.get_server_info(decoded_path)
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found: {decoded_path}",
        )

    # Access control — admins bypass; non-admins must be able to reach the server.
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        accessible_servers = user_context.get("accessible_servers", []) if user_context else []
        has_access = await server_service.user_can_access_server_path(
            decoded_path, accessible_servers
        )
        if not has_access:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    try:
        versions_response = await server_service.get_server_versions(decoded_path)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    # Strip internal backend URLs (including per-version proxy_pass_url) for
    # non-admins in with-gateway mode, matching the sibling read endpoints.
    if should_redact_backend_urls(user_context):
        redact_server_backend_fields(versions_response)

    return versions_response


@router.get("/servers/{service_path:path}/connect-config")
async def get_server_connect_config(
    request: Request,
    service_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_header_only)] = None,
):
    """Return decrypted connect-time config for a server.

    Includes the list of custom HTTP headers with their plaintext values,
    ready to be rendered into the Connect-button JSON.
    """
    from ..utils.credential_encryption import decrypt_custom_headers

    set_audit_action(
        request,
        "read",
        "server.connect_config",
        resource_id=service_path,
        description=f"Fetch connect-config for {service_path}",
    )

    if not service_path.startswith("/"):
        service_path = "/" + service_path

    # Strip /connect-config suffix if path routing included it
    if service_path.endswith("/connect-config"):
        service_path = service_path[: -len("/connect-config")]

    server_info = await server_service.get_server_info(service_path, include_credentials=True)
    if not server_info:
        raise HTTPException(status_code=404, detail="Service path not found")

    # Not a view_all read (issue #2099): this route returns DECRYPTED custom
    # headers, which can carry stored credentials. Only admins and users who can
    # reach the server get them.
    if not user_context.get("is_admin"):
        accessible_servers = user_context.get("accessible_servers", [])
        has_access = await server_service.user_can_access_server_path(
            service_path, accessible_servers
        )
        if not has_access:
            detail = (
                VIEW_ALL_CONNECT_CONFIG_DENIED
                if can_view_all(user_context)
                else "You do not have access to this server"
            )
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)

    encrypted = server_info.get("custom_headers_encrypted") or []
    custom_headers = decrypt_custom_headers(encrypted)
    decrypt_failures = len(encrypted) - len(custom_headers)

    # OAuth IDE login: per-server client_id overrides the registry-wide default.
    # When present, the frontend emits a token-less, login-button Connect config.
    oauth_client_id = server_info.get("oauth_client_id") or (settings.ide_oauth_client_id or None)

    # Fixed loopback callback port for IdPs that match redirect_uri literally
    # (Okta/Entra/Cognito). 0 means "omit" (Keycloak/DCR don't need it). Only
    # meaningful alongside a resolved oauth_client_id. Surfaced so the dialog can
    # emit --callback-port and the IDE stops using a random port the IdP rejects.
    callback_port = settings.ide_oauth_callback_port or None

    # Optional scope for the Claude Code Connect snippet (local|project|user).
    # Empty (default) => the frontend omits --scope, keeping Claude Code's own
    # default. Only affects the displayed Claude Code command.
    connect_scope = settings.ide_connect_scope or None

    return {
        "path": service_path,
        "server_name": server_info.get("server_name"),
        "auth_scheme": server_info.get("auth_scheme", "none"),
        "auth_header_name": server_info.get("auth_header_name"),
        "custom_headers": custom_headers,
        "oauth_client_id": oauth_client_id,
        "oauth_callback_port": callback_port,
        "connect_scope": connect_scope,
        "append_mcp_path": server_info.get("append_mcp_path"),
        # Per-user egress credential vault mode. When "oauth_user", the gateway
        # injects the user's vaulted upstream token on egress, so the Connect
        # config must NOT emit a server Authorization/API-key header (the client
        # sends none; a placeholder would be forwarded verbatim and break it).
        "egress_auth_mode": server_info.get("egress_auth_mode", "none"),
        "decrypt_failures": decrypt_failures,
    }


# IMPORTANT: This catch-all route must remain AFTER all /servers/{path}/... suffixed routes


@router.put("/servers/{path:path}")
async def update_server_endpoint(
    http_request: Request,
    path: str,
    body: ServerUpdateRequest,
    response: Response,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Replace a registered server's mutable metadata.

    Registrant-only fields (timestamps, identity anchors, deployment,
    credential blobs) are preserved from storage even if a client sends
    them. Auth/credential mutation goes through
    PATCH /api/servers/{path}/auth-credential.

    Concurrency: when ``If-Match`` is supplied the request is rejected
    with 412 if the stored ``updated_at`` no longer matches.
    """
    path = _normalize_server_path(path)

    existing = await server_service.get_server_info(path, include_credentials=True)
    _refuse_openapi_managed(existing, "replace")
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    set_audit_action(
        http_request,
        "update",
        "server",
        resource_id=path,
        description=f"Update server {existing.get('server_name', path)}",
        metadata={"had_if_match": if_match is not None},
    )

    sync_metadata = existing.get("sync_metadata") or {}
    if sync_metadata.get("is_federated") or sync_metadata.get("is_read_only"):
        source_peer = sync_metadata.get("source_peer_id", "unknown peer registry")
        logger.warning(
            f"User {user_context['username']} attempted to update federated server {path} "
            f"from {source_peer}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Server '{path}' is synced from {source_peer} and cannot be "
                f"updated locally. Update at the source registry, or remove "
                f"the peer federation."
            ),
        )

    _check_server_permission(
        "modify",
        existing.get("server_name", path),
        user_context,
    )

    if (
        not user_context.get("is_admin")
        and existing.get("registered_by") != user_context["username"]
    ):
        logger.warning(
            f"User {user_context['username']} attempted to update server {path} "
            f"owned by {existing.get('registered_by')}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only update servers you registered",
        )

    client_ts = parse_if_match(if_match)
    if client_ts is not None:
        server_ts = updated_ms(
            _to_dt(existing.get("updated_at")),
            _to_dt(existing.get("registered_at")),
        )
        if client_ts != server_ts:
            logger.warning(
                "update_server_endpoint if_match_mismatch path=%s user=%s "
                "client_ts=%d server_ts=%d",
                path,
                user_context["username"],
                client_ts,
                server_ts,
            )
            raise HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail="If-Match does not match current server version",
            )

    incoming = body.model_dump(exclude_unset=False, mode="json")
    if body.provider is not None:
        incoming["provider"] = body.provider.model_dump()

    merged = _merge_server_update(existing, incoming)

    # Lifecycle status change via PUT is gated like PATCH (Issue #1330).
    old_status = existing.get("status") or "active"
    new_status = merged.get("status") or "active"
    if new_status != old_status:
        _check_lifecycle_status_permission(
            existing.get("server_name", path),
            user_context,
        )

    gate_result = await check_registration_gate(
        asset_type="server",
        operation="update",
        source_api=f"/api/servers/{path}",
        registration_payload=merged,
        raw_headers=http_request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied server update '{path}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Full-card write; the If-Match revision joins the atomic repository write.
    success = await server_service.update_server(
        path,
        merged,
        scan_on_registration=existing.get("deployment") != "local",
        expected_updated_at=(existing.get("updated_at") if client_ts is not None else None),
    )
    if not success:
        if client_ts is not None:
            raise HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail="If-Match does not match current server version",
            )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Failed to save server"},
        )

    if existing.get("deployment") != "local" and (
        existing.get("proxy_pass_url") != merged.get("proxy_pass_url")
        or merged.get("security_scan_pending")
    ):
        asyncio.create_task(
            _perform_security_scan_on_registration(
                path,
                merged.get("proxy_pass_url"),
                merged,
                merged.get("headers") or [],
            )
        )

    asyncio.create_task(
        send_registration_webhook(
            event_type="update",
            registration_type="server",
            card_data=strip_credentials_from_dict(dict(merged)),
            performed_by=user_context.get("username"),
        )
    )

    fresh = await server_service.get_server_info(path)
    if fresh is None:
        # Concurrent delete is unlikely but defensible.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}' after update",
        )

    response.headers["ETag"] = weak_etag_for_timestamp(
        _to_dt(fresh.get("updated_at")),
        _to_dt(fresh.get("registered_at")),
    )

    logger.info(
        "update_server_endpoint success path=%s user=%s if_match_supplied=%s",
        path,
        user_context["username"],
        if_match is not None,
    )

    return fresh


@router.patch("/servers/{path:path}")
async def patch_server_endpoint(
    http_request: Request,
    path: str,
    patch_body: ServerCardPatch,
    response: Response,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Apply an RFC 7396 JSON Merge Patch to a server's metadata.

    Only fields explicitly supplied are changed. Registrant-only fields
    are rejected by the ServerCardPatch validator before this handler
    runs; this handler additionally re-pins them defensively.

    Auth/credential mutation goes through
    PATCH /api/servers/{path}/auth-credential.
    """
    path = _normalize_server_path(path)

    existing = await server_service.get_server_info(path, include_credentials=True)
    _refuse_openapi_managed(existing, "edit")
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    set_audit_action(
        http_request,
        "update",
        "server",
        resource_id=path,
        description=f"Patch server {existing.get('server_name', path)}",
        metadata={"had_if_match": if_match is not None},
    )

    sync_metadata = existing.get("sync_metadata") or {}
    if sync_metadata.get("is_federated") or sync_metadata.get("is_read_only"):
        source_peer = sync_metadata.get("source_peer_id", "unknown peer registry")
        logger.warning(
            f"User {user_context['username']} attempted to patch federated server {path} "
            f"from {source_peer}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Server '{path}' is synced from {source_peer} and cannot be "
                f"patched locally. Patch at the source registry, or remove "
                f"the peer federation."
            ),
        )

    _check_server_permission(
        "modify",
        existing.get("server_name", path),
        user_context,
    )

    if (
        not user_context.get("is_admin")
        and existing.get("registered_by") != user_context["username"]
    ):
        logger.warning(
            f"User {user_context['username']} attempted to patch server {path} "
            f"owned by {existing.get('registered_by')}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only patch servers you registered",
        )

    client_ts = parse_if_match(if_match)
    if client_ts is not None:
        server_ts = updated_ms(
            _to_dt(existing.get("updated_at")),
            _to_dt(existing.get("registered_at")),
        )
        if client_ts != server_ts:
            logger.warning(
                "patch_server_endpoint if_match_mismatch path=%s user=%s client_ts=%d server_ts=%d",
                path,
                user_context["username"],
                client_ts,
                server_ts,
            )
            raise HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail="If-Match does not match current server version",
            )

    patch_dict = patch_body.model_dump(exclude_unset=True, by_alias=False, mode="json")
    if not patch_dict:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty patch body",
        )

    # Only supplied fields are written; null-valued fields stay in the scope.
    patch_fields = sorted(patch_dict.keys())

    # Changing the lifecycle status requires a dedicated permission (Issue #1330),
    # separate from modify_service, so a scope can grant "edit metadata" without
    # "promote/deprecate". Only enforced when the status actually changes.
    # Admins always pass (backwards compatible: existing admin scopes predate
    # this permission); non-admins need change_lifecycle_status explicitly.
    if "status" in patch_dict:
        old_status = existing.get("status") or "active"
        new_status = patch_dict.get("status") or "active"
        if new_status != old_status:
            _check_lifecycle_status_permission(
                existing.get("server_name", path),
                user_context,
            )

    merged = _merge_server_update(existing, patch_dict)

    gate_result = await check_registration_gate(
        asset_type="server",
        operation="update",
        source_api=f"/api/servers/{path}",
        registration_payload=merged,
        raw_headers=http_request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied server patch '{path}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    success = await server_service.update_server(
        path,
        merged,
        updated_fields=patch_fields,
        scan_on_registration=existing.get("deployment") != "local",
        expected_updated_at=(existing.get("updated_at") if client_ts is not None else None),
    )
    if not success:
        if client_ts is not None:
            raise HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail="If-Match does not match current server version",
            )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Failed to save server"},
        )

    if (
        "proxy_pass_url" in patch_dict
        and existing.get("deployment") != "local"
        and (
            existing.get("proxy_pass_url") != merged.get("proxy_pass_url")
            or merged.get("security_scan_pending")
        )
    ):
        asyncio.create_task(
            _perform_security_scan_on_registration(
                path,
                merged.get("proxy_pass_url"),
                merged,
                merged.get("headers") or [],
            )
        )

    asyncio.create_task(
        send_registration_webhook(
            event_type="update",
            registration_type="server",
            card_data=strip_credentials_from_dict(dict(merged)),
            performed_by=user_context.get("username"),
        )
    )

    fresh = await server_service.get_server_info(path)
    if fresh is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}' after patch",
        )

    response.headers["ETag"] = weak_etag_for_timestamp(
        _to_dt(fresh.get("updated_at")),
        _to_dt(fresh.get("registered_at")),
    )

    logger.info(
        "patch_server_endpoint success path=%s user=%s if_match_supplied=%s",
        path,
        user_context["username"],
        if_match is not None,
    )

    return fresh


@router.get("/servers/{path:path}")
async def get_server(
    request: Request,
    path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """
    Get detailed information about a single MCP server.

    Returns the server card including tools, versions, and health status.
    Mirrors the GET /api/agents/{path} endpoint pattern.

    When `security_scan_pending` is true, the gateway holds the route until
    the registration scan finishes, even if the server is healthy.

    **Authentication:** JWT Bearer token (via nginx X-User header)

    **Path parameter:**
    - `path`: Server path (e.g., /my-server)

    **Response:**
    - `200 OK`: Server details
    - `403 Forbidden`: User lacks access
    - `404 Not Found`: Server not found

    **Example:**
    ```bash
    curl -X GET https://registry.example.com/api/servers/my-server \\
      -H "Authorization: Bearer $JWT_TOKEN"
    ```
    """
    set_audit_action(
        request,
        "read",
        "server",
        resource_id=path,
        description=f"Read server {path}",
    )

    # Normalize path — add leading slash if missing
    if not path.startswith("/"):
        path = "/" + path

    # Look up server
    server_info = await server_service.get_server_info(path)
    if not server_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Server not found at path '{path}'",
        )

    # Access control — admin users bypass checks
    if not can_skip_read_visibility(user_context):  # admins and view_all holders (#2099)
        accessible_servers = user_context.get("accessible_servers", [])
        has_access = await server_service.user_can_access_server_path(path, accessible_servers)
        if not has_access:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this server",
            )

    # Defense in depth: project a fresh recursive token-free response even
    # though ServerService already strips credentials on ordinary reads.
    server_info = strip_credentials_from_dict(server_info)

    # The registry's OWN backend-auth credential config is owner-or-admin on its
    # dedicated GETs, and this endpoint gates only on user_can_access_server_path --
    # weaker still. strip_credentials_from_dict above removes only the *_encrypted /
    # client_secret names, so token_url, client_id, the custom authorize/token
    # endpoints and the designated principal's OIDC sub would all survive it.
    redact_oauth_config_for_non_owner(server_info, user_context)

    # Strip internal backend URLs for non-admin users in with-gateway mode.
    # In registry-only mode, users need the URL to connect directly.
    if should_redact_backend_urls(user_context):
        redact_server_backend_fields(server_info)

    # Prune the tool_list to what this caller may see, matching the list
    # endpoint (GET /servers), the tool catalog, and get_server_details. A
    # caller with server access but a restricted tool set must not read tool
    # names outside that set. Fails closed; admin/wildcard pass through.
    await _apply_tool_visibility(server_info, path, user_context, endpoint="server_detail")

    # Normalize visibility for servers stored before the write-side fix
    # always persisted the field (#1181). Matches the default-on-read
    # pattern already used by agents, search, and federation responses.
    server_info.setdefault("visibility", "public")

    # Normalize metadata for servers stored before the write-side fix
    # always persisted the field (#1165). The list endpoint already does
    # this via server_info.get("metadata", {}); mirror it here so the
    # single-GET contract matches and clients never have to special-case
    # absent vs empty.
    if not isinstance(server_info.get("metadata"), dict):
        server_info["metadata"] = {}

    return JSONResponse(
        status_code=200,
        content=json.loads(json.dumps(server_info, default=str)),
    )
