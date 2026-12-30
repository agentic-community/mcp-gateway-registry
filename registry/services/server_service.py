import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from ..auth.ownership import (
    OWNER_FIELD_KEYS,
    strip_owner_fields,
)
from ..core.mcp_apps import count_mcp_app_tools
from ..core.metrics import ASSET_ID_CONFLICT_TOTAL
from ..exceptions import AssetIdConflictError
from ..repositories.factory import get_server_repository
from ..repositories.interfaces import ServerRepositoryBase
from ..schemas.security import SecurityScanConfig, SecurityScanResult, ToolOverride
from ..utils.credential_encryption import (
    _migrate_auth_type_to_auth_scheme,
    strip_credentials_from_dict,
)
from ..utils.path_utils import make_version_id
from ..utils.url_guard import (
    proxy_profile_for_entity_target,
    validate_proxy_pass_url,
    validate_server_path,
    validate_url,
)
from .openapi_ownership import (
    check_openapi_ownership,
    openapi_mcp_feature_on,
    without_hidden_records,
)
from .security_pending import SECURITY_PENDING_TAG, tags_after_passing_scan
from .server_scan_hold import hold_routes_enabled, new_scan_id, route_scan_pending

logger = logging.getLogger(__name__)

# MCP 2026-07-28 deprecates HTTP+SSE with a twelve-month window, so the gateway
# keeps routing it until at least this date.
SSE_TRANSPORT_REMOVAL_EARLIEST: str = "2027-07-28"


def _validate_endpoint_fields(
    server_info: dict[str, Any],
    *,
    server_path: str | None,
    registered_target_url: str | None,
) -> None:
    """Validate optional endpoint overrides against the registered target.

    Ordinary servers use the standard proxy profile. The built-in
    ``airegistry-tools`` record may use its private-host profile only when the
    actual override has an exact normalized outbound identity approved by that
    profile; a different host, port, path, or query is rejected.
    """
    for field_name in ("mcp_endpoint", "sse_endpoint"):
        value = server_info.get(field_name)
        if not value:
            continue
        profile = proxy_profile_for_entity_target(
            "mcp_server", server_path, registered_target_url, value
        )
        validate_url(
            value,
            profile=profile,
            reject_nginx_metacharacters=True,
            resolve=False,
        )


def _warn_if_sse_only(
    server_info: dict[str, Any],
) -> None:
    """Log a warning for a server registered with only the HTTP+SSE transport.

    MCP 2026-07-28 deprecates HTTP+SSE. The gateway still routes it; this gives
    operators notice before support is removed (no earlier than
    SSE_TRANSPORT_REMOVAL_EARLIEST).
    """
    transports = server_info.get("supported_transports") or []
    if list(transports) != ["sse"]:
        return
    logger.warning(
        "Server %s registers only the deprecated HTTP+SSE transport. MCP 2026-07-28 "
        "deprecates it; gateway support may be removed no earlier than %s. Move the "
        "server to streamable-http.",
        server_info.get("path"),
        SSE_TRANSPORT_REMOVAL_EARLIEST,
    )


def _sync_mcp_app_count(
    server_info: dict[str, Any],
    updated_fields: list[str] | None,
) -> list[str] | None:
    """Recompute num_mcp_app_tools whenever a write carries a tool_list.

    Every path that stores a tool list (registration, the PUT update, federation
    and import, the health check) goes through register_server or update_server,
    so doing it here keeps the MCP App badge in step with the stored tools.

    Args:
        server_info: The server dict being written; updated in place.
        updated_fields: A field-scoped write's field list, or None for a full write.

    Returns:
        The field list to use, with num_mcp_app_tools added when it is scoped.
    """
    if "tool_list" not in server_info:
        return updated_fields
    server_info["num_mcp_app_tools"] = count_mcp_app_tools(server_info.get("tool_list"))
    if updated_fields is None or "tool_list" not in updated_fields:
        return updated_fields
    if "num_mcp_app_tools" in updated_fields:
        return updated_fields
    return [*updated_fields, "num_mcp_app_tools"]


def path_in_accessible_servers(
    path: str,
    accessible_servers: list[str],
) -> bool:
    """Return True if ``accessible_servers`` grants access to the server at ``path``.

    "*" grants every server. Otherwise names compare with slashes stripped, so
    "currenttime", "/currenttime" and "/currenttime/" all match. Does not check
    that the server exists; ``user_can_access_server_path`` does that.

    Args:
        path: The server path.
        accessible_servers: The caller's accessible server names.

    Returns:
        True if the caller has access to the server.
    """
    if "*" in accessible_servers:
        return True
    technical_name = path.strip("/")
    for accessible_server in accessible_servers:
        if technical_name == accessible_server.strip("/"):
            return True
    return False


class ServerService:
    """Service for managing server registration and state."""

    def __init__(self):
        self._repo: ServerRepositoryBase = get_server_repository()
        from ..repositories.factory import get_search_repository

        self._search_repo = get_search_repository()

    def _prepare_server_dict(
        self,
        server_dict: dict[str, Any],
        include_credentials: bool = False,
    ) -> dict[str, Any]:
        """Apply read-time migration and optionally strip credentials.

        Args:
            server_dict: Raw server dict from storage.
            include_credentials: If True, keep encrypted credentials in the dict.

        Returns:
            Prepared server dict with auth_scheme migrated and credentials
            optionally stripped.
        """
        prepared = dict(server_dict)
        _migrate_auth_type_to_auth_scheme(prepared)
        if not include_credentials:
            prepared = strip_credentials_from_dict(prepared)
            if "pending_route_scan_id" in prepared:
                prepared["security_scan_pending"] = route_scan_pending(prepared)
                prepared.pop("pending_route_scan_id")
        return prepared

    async def load_servers_and_state(self):
        """Load server definitions and persisted state from repository."""
        # Delegate to repository - no longer maintains service-level cache
        await self._repo.load_all()

    async def register_server(
        self,
        server_info: dict[str, Any],
        is_version_registration: bool = False,
        *,
        scan_on_registration: bool = False,
    ) -> dict[str, Any]:
        """
        Register a new server or a new version of an existing server.

        If a server with the same path exists:
        - If new server has a different version, register as inactive version
        - If same version or no version specified, return 409 conflict

        Args:
            server_info: Server configuration dict
            is_version_registration: Internal flag, True when called recursively for version
            scan_on_registration: This caller schedules a local security scan.

        Returns:
            Dict with 'success', 'message', and optionally 'is_new_version' keys
        """
        path = server_info.get("path")
        new_version = server_info.get("version")
        _warn_if_sse_only(server_info)
        _sync_mcp_app_count(server_info, None)

        # Fail-closed URL validation on every registration path (dashboard/API,
        # internal register, CLI, federation import) before anything is
        # persisted. Rejects non-http(s) schemes, nginx metacharacters, and
        # private/metadata targets (unless the operator allowlisted the internal
        # target). Raises UrlValidationError -> HTTP 400.
        proxy_pass_url = server_info.get("proxy_pass_url")
        if proxy_pass_url:
            validate_proxy_pass_url(proxy_pass_url, server_path=path)
        # Only the OpenAPI MCP server service may create a record that points at
        # the openapi-mcp container (issue #2022).
        check_openapi_ownership(server_info)

        # Alternate endpoints are bound to the registered target identity.
        _validate_endpoint_fields(
            server_info, server_path=path, registered_target_url=proxy_pass_url
        )

        # The path is interpolated into nginx location directives; reject any
        # nginx metacharacters so a crafted path cannot inject config.
        if path:
            validate_server_path(path)

        # Check if server with this path already exists
        existing_server = await self._repo.get(path)

        if existing_server:
            existing_version = existing_server.get("version", "v1.0.0")

            # If new version is specified and different, register as new version
            if new_version and new_version != existing_version:
                logger.info(
                    f"Server {path} exists with version {existing_version}, "
                    f"registering {new_version} as new version"
                )

                # Use add_server_version to create the inactive version document
                try:
                    await self.add_server_version(
                        path=path,
                        version=new_version,
                        proxy_pass_url=server_info.get("proxy_pass_url"),
                        mcp_endpoint=server_info.get("mcp_endpoint"),
                        status=server_info.get("status", "stable"),
                        is_default=False,
                    )
                    return {
                        "success": True,
                        "message": f"Registered version {new_version} for existing server {path}",
                        "is_new_version": True,
                        "existing_version": existing_version,
                    }
                except ValueError as e:
                    return {
                        "success": False,
                        "message": str(e),
                        "is_new_version": False,
                    }

            # Same version or no version - conflict
            return {
                "success": False,
                "message": f"Server already exists at path {path} with version {existing_version}",
                "is_new_version": False,
            }

        # Id uniqueness pre-check (#1276): a caller-supplied id must not
        # collide with an existing asset. Return a failure dict (mirrors the
        # path-conflict contract above) so the routes surface a 409.
        asset_id = server_info.get("id")
        if asset_id and await self._repo.find_by_id(asset_id):
            logger.warning(f"Server registration rejected: id '{asset_id}' already exists")
            ASSET_ID_CONFLICT_TOTAL.labels(asset_type="server").inc()
            return {
                "success": False,
                "message": f"Server with id '{asset_id}' already exists",
                "is_new_version": False,
                "error_type": "id_conflict",
            }

        # New server - create it
        # Initialize version metadata for new servers
        if not server_info.get("version"):
            server_info["version"] = "v1.0.0"
        server_info["is_active"] = True

        # Gateway-proxy SSRF layer 2 (no-op unless is_proxied): resolve the target
        # hostname and validate every resolved IP against the egress policy, then
        # pin the resolved IPs. Rejects a metadata/private target at registration.
        if server_info.get("is_proxied"):
            from ..schemas.proxy_mixin import validate_and_pin_proxy_target

            pin = await validate_and_pin_proxy_target("mcp_server", server_info)
            if pin:
                server_info["proxy_resolved_ips"] = pin["proxy_resolved_ips"]
                server_info["proxy_target_host"] = pin["proxy_target_host"]

        # Only registration paths which also schedule a scan can hold a route.
        # Federation and bulk import do not scan locally.
        server_info.pop("security_scan_pending", None)
        server_info.pop("pending_route_scan_id", None)
        stored = server_info
        if scan_on_registration and proxy_pass_url and server_info.get("deployment") != "local":
            if scan_id := new_scan_id():
                stored = {**server_info, "pending_route_scan_id": scan_id}

        try:
            result = await self._repo.create(stored)
            if stored is not server_info:
                # Preserve create()'s generated timestamps and initial state on
                # the caller's card, but never expose the internal scan id.
                server_info.update(
                    {k: v for k, v in stored.items() if k != "pending_route_scan_id"}
                )
                server_info["security_scan_pending"] = True
        except AssetIdConflictError as e:
            # Lost the insert race after the pre-check (#1276).
            logger.warning(f"Server registration id conflict (race): {e}")
            ASSET_ID_CONFLICT_TOTAL.labels(asset_type="server").inc()
            return {
                "success": False,
                "message": f"Server with id '{e.asset_id}' already exists",
                "is_new_version": False,
                "error_type": "id_conflict",
            }

        if result:
            # Index in search backend
            try:
                is_enabled = await self._repo.get_state(path)
                await self._search_repo.index_server(path, server_info, is_enabled)
            except Exception as e:
                logger.error(f"Failed to index server {path}: {e}")
                # Don't fail the primary operation

            return {
                "success": True,
                "message": f"Server registered at {path}",
                "is_new_version": False,
            }

        return {
            "success": False,
            "message": f"Failed to register server at {path}",
            "is_new_version": False,
        }

    async def _clear_credentials_on_repoint(
        self,
        path: str,
        server_info: dict[str, Any],
        updated_fields: list[str] | None,
    ) -> list[str] | None:
        """Drop stored upstream credentials when an update changes an outbound URL.

        Credential-misdirection guard for every server write. The custom headers,
        the backend credential and backend OAuth config were entered for the old
        URL, and an admin approved any OBO egress for it. When the update changes
        any outbound URL (proxy_pass_url, proxy_target_url, mcp_endpoint or
        sse_endpoint), they are cleared in ``server_info`` so the same write
        removes them. The comparison reads the stored record, never a caller
        snapshot, and does not depend on whether the server is enabled, so a
        repoint made while the server is disabled is still caught.

        Args:
            path: Server path being updated.
            server_info: The update payload. Cleared fields are set in place.
            updated_fields: The caller's field scope, or None for a full write.

        Returns:
            ``updated_fields`` widened with every cleared field name, so a
            field-scoped write persists the clear. None stays None.
        """
        from ..schemas.proxy_mixin import (
            OUTBOUND_URL_FIELDS,
            clear_backend_credentials_on_repoint,
            clear_upstream_headers,
            outbound_target_changed,
        )

        if not any(field in server_info for field in OUTBOUND_URL_FIELDS):
            return updated_fields
        existing = dict(await self._repo.get(path) or {})
        merged = {**existing, **server_info}
        if not outbound_target_changed(existing, merged):
            return updated_fields

        cleared = list(clear_upstream_headers(server_info))
        cleared_credentials = clear_backend_credentials_on_repoint(server_info, existing, merged)
        if cleared_credentials:
            logger.info(
                f"Repoint of {path} cleared stored backend credential fields "
                f"{list(cleared_credentials)}"
            )
            self._evict_backend_tokens(path)
        if "egress_auth_mode" in cleared_credentials:
            # Name the server only: egress_oauth also holds a client secret, so
            # nothing read from it is logged.
            logger.warning(
                f"Repoint of {path} turned off its admin-approved OBO egress. An admin "
                "must configure egress for this server again before tokens are "
                "exchanged for it."
            )
        cleared.extend(cleared_credentials)
        if updated_fields is None:
            return None
        return [*updated_fields, *cleared]

    def _evict_backend_tokens(
        self,
        path: str,
    ) -> None:
        """Drop the cached client-credentials or OBO token for a server path."""
        from ..core import backend_oauth

        backend_oauth.invalidate(path)

    async def update_server(
        self,
        path: str,
        server_info: dict[str, Any],
        *,
        updated_fields: list[str] | None = None,
        expected_updated_at: str | None = None,
        scan_on_registration: bool = False,
    ) -> bool:
        """Update an existing server.

        Args:
            scan_on_registration: The caller schedules a scan on a backend URL change.
            updated_fields: When given, only these fields and their derived
                fields are persisted. Concurrent writes to other fields survive.
                None writes every field. Search indexes the stored document
                read back after the write with credentials removed.
            expected_updated_at: When given, the update only lands if the
                stored ``updated_at`` still equals this value, enforced
                atomically in the repository write.

        Raises:
            UrlValidationError: If the update sets a proxy_pass_url that fails
                SSRF/scheme validation. Validation only runs when the update
                payload actually carries a proxy_pass_url, so health-status and
                tool-list updates are unaffected.

        Note:
            Every branch below that writes into ``server_info`` MUST also extend
            ``updated_fields`` when it is not None. A field-scoped write persists
            only the named fields, so an unnamed mutation is silently discarded
            -- which is how a re-pinned proxy target once kept its stale IPs and
            a repointed server once kept the previous host's credential. Prefer a
            helper that returns the names it wrote (see
            ``clear_upstream_headers_on_repoint``) over restating them here.

            Owner fields (``owner_id``, ``owner_provider``) are removed from
            ``server_info`` in place, so no update can change who owns the record.
        """
        strip_owner_fields(server_info)
        # A full-card edit must never restore an old hold or release a new one.
        server_info.pop("security_scan_pending", None)
        server_info.pop("pending_route_scan_id", None)
        caller_card = server_info
        if updated_fields is not None:
            updated_fields = [name for name in updated_fields if name not in OWNER_FIELD_KEYS]
            # A caller snapshot may contain stale context. Only selected fields
            # can trigger derived writes; read target context from storage below.
            selected_fields = set(updated_fields)
            server_info = {
                key: value for key, value in server_info.items() if key in selected_fields
            }
        updated_fields = _sync_mcp_app_count(server_info, updated_fields)
        # Validate the merged target state whenever a target-bearing field is
        # edited. This prevents an existing built-in registration from lending
        # its privileged profile to a different mcp_endpoint/sse_endpoint.
        # metadata is included because it carries the OpenAPI MCP ownership
        # marker: dropping it while keeping the container target, or keeping it
        # while repointing the target, must both be refused (issue #2022).
        target_fields = ("proxy_pass_url", "mcp_endpoint", "sse_endpoint", "metadata")
        if any(field in server_info for field in target_fields):
            existing = await self._repo.get(path)
            merged = dict(existing or {})
            merged.update(server_info)
            registered_target = merged.get("proxy_pass_url")
            if registered_target:
                validate_proxy_pass_url(registered_target, server_path=path)
            check_openapi_ownership(merged)
            _validate_endpoint_fields(
                merged,
                server_path=path,
                registered_target_url=registered_target,
            )
            if (
                scan_on_registration
                and "proxy_pass_url" in server_info
                and registered_target
                and merged.get("deployment") != "local"
            ):
                # A writer that saw an unchanged URL must not restore it
                # after a simultaneous repoint without starting a scan.
                if hold_routes_enabled() and expected_updated_at is None:
                    expected_updated_at = (existing or {}).get("updated_at")
                if registered_target != (existing or {}).get("proxy_pass_url"):
                    server_info = {**server_info, "pending_route_scan_id": new_scan_id()}
                    if updated_fields is not None:
                        updated_fields = [*updated_fields, "pending_route_scan_id"]
        # Gateway-proxy SSRF layer 2 on the MERGED state. This is the single choke
        # point for every server-update call site (PATCH, version swap, etc.), so
        # a hostname proxy target that resolves to a metadata/private IP is rejected
        # here rather than persisted unchecked. Only touches the DB when a proxy
        # field is present in the update payload. Mirrors the skill/agent pattern.
        # proxy_pass_url is included: for an MCP server resolve_proxy_target falls
        # back to it when proxy_target_url is unset, so changing it on an already
        # is_proxied server changes the effective target and must re-validate.
        _proxy_fields = ("is_proxied", "proxy_target_url", "proxy_pass_url")
        if any(f in server_info for f in _proxy_fields):
            from ..schemas.proxy_mixin import validate_and_pin_proxy_target

            existing = await self._repo.get(path)
            merged = dict(existing or {})
            merged.update(server_info)
            # An update touching the proxy config re-validates from scratch, so a
            # prior refresh auto-disable must not suppress resolution here.
            merged["proxy_disabled_reason"] = None
            if merged.get("is_proxied"):
                pin = await validate_and_pin_proxy_target("mcp_server", merged)
                if pin:
                    server_info["proxy_resolved_ips"] = pin["proxy_resolved_ips"]
                    server_info["proxy_target_host"] = pin["proxy_target_host"]
                # Re-enabling clears any prior refresh auto-disable.
                server_info["proxy_disabled_reason"] = None
                if updated_fields is not None:
                    updated_fields = [
                        *updated_fields,
                        "proxy_resolved_ips",
                        "proxy_target_host",
                        "proxy_disabled_reason",
                    ]
        updated_fields = await self._clear_credentials_on_repoint(
            path,
            server_info,
            updated_fields,
        )

        result = await self._repo.update(
            path,
            server_info,
            updated_fields=updated_fields,
            expected_updated_at=expected_updated_at,
        )

        if result:
            if server_info.get("pending_route_scan_id"):
                # The stored URL may have changed since the handler read it.
                # Make sure it queues a scan even in that case.
                caller_card["security_scan_pending"] = True
            # Update search index
            try:
                is_enabled = await self._repo.get_state(path)
                current_info = await self.get_server_info(path)
                if current_info is not None:
                    await self._search_repo.index_server(path, current_info, is_enabled)
            except Exception as e:
                logger.error(f"Failed to update search index after server update: {e}")

            # Regenerate nginx config if enabled
            if await self._repo.get_state(path):
                from ..core.nginx_service import nginx_reload_scheduler

                nginx_reload_scheduler.mark_dirty()

        return result

    async def toggle_service(self, path: str, enabled: bool) -> bool:
        """Toggle service enabled/disabled state."""
        result = await self._repo.set_state(path, enabled)

        if result:
            from ..core.nginx_service import nginx_reload_scheduler

            nginx_reload_scheduler.mark_dirty()

        return result

    @staticmethod
    def is_safe_override_key(tool_name: str) -> bool:
        """Whether a tool name can be used as a Mongo field key.

        Tool names become keys under ``tool_overrides``. A name containing
        "." would be read by $set as a nested path (creating {"a": {"b": ...}}
        instead of the key "a.b"), so the read side would never find it and
        the block would silently fail open. A leading "$" is rejected by the
        server outright.
        """
        return bool(tool_name) and "." not in tool_name and not tool_name.startswith("$")

    async def set_tool_blocked(
        self,
        path: str,
        tool_name: str,
        blocked: bool,
        *,
        source: str = "admin",
        reason: str | None = None,
        updated_by: str | None = None,
    ) -> bool:
        """Block or unblock a single tool on a server.

        Callers must validate tool_name against the server's tool_list before
        calling; this only guards the Mongo-key constraint.

        Returns:
            True if the server was found and updated.
        """
        if not self.is_safe_override_key(tool_name):
            logger.warning(
                f"Refusing to set override for unusable tool key: "
                f"server='{path}' tool='{tool_name}'"
            )
            return False

        override = ToolOverride(
            blocked=blocked,
            source=source,
            reason=reason,
            updated_at=datetime.now(UTC).isoformat(),
            updated_by=updated_by or "system",
        ).model_dump()
        # No cache to invalidate: the proxy reads block state fresh on every
        # tools/call, so the change takes effect on the next request.
        return await self._repo.set_tool_override(path, tool_name, override)

    # Severities that trigger an automatic block. Scanner emits uppercase
    # (e.g. "SAFE", "HIGH"), so compare case-insensitively.
    _AUTO_BLOCK_SEVERITIES = frozenset({"critical", "high"})

    @classmethod
    def _extract_unsafe_tools(cls, raw_output: dict[str, Any]) -> dict[str, str]:
        """Map tool_name -> reason for tools a scan flagged CRITICAL/HIGH.

        raw_output["tool_results"] is a LIST of per-tool entries, each with a
        "findings" map keyed by analyzer; a tool is unsafe if ANY analyzer
        reports critical/high. Tool names unusable as Mongo keys are skipped
        with a warning rather than written somewhere the read side can't see.
        """
        unsafe: dict[str, str] = {}
        tool_results = raw_output.get("tool_results") or []
        if not isinstance(tool_results, list):
            return unsafe

        for entry in tool_results:
            if not isinstance(entry, dict):
                continue
            if entry.get("item_type") not in (None, "tool"):
                continue
            tool_name = entry.get("tool_name")
            if not tool_name or not isinstance(tool_name, str):
                continue

            findings = entry.get("findings") or {}
            if not isinstance(findings, dict):
                continue

            for analyzer_name, analyzer_findings in findings.items():
                if not isinstance(analyzer_findings, dict):
                    continue
                severity = str(analyzer_findings.get("severity", "")).lower()
                if severity not in cls._AUTO_BLOCK_SEVERITIES:
                    continue
                if not cls.is_safe_override_key(tool_name):
                    logger.warning(
                        f"Scan flagged '{tool_name}' as {severity.upper()} but the name "
                        f"cannot be used as an override key; NOT auto-blocking"
                    )
                    break
                threats = analyzer_findings.get("threat_names") or []
                threat_label = ",".join(str(t) for t in threats) if threats else analyzer_name
                unsafe[tool_name] = f"{severity.upper()}:{threat_label}"
                break  # one finding is enough to block this tool

        return unsafe

    async def reconcile_security_blocks(
        self,
        path: str,
        raw_output: dict[str, Any],
    ) -> dict[str, Any]:
        """Recompute a server's tool_overrides after a scan.

        Rules:
          - Admin decisions always win and are never touched. This includes an
            admin *unblock* of a previously auto-blocked tool: if it were not
            preserved, the next rescan would silently re-block it and the admin
            toggle would be meaningless.
          - source="security_scan" entries are rebuilt from this scan only, so
            a tool that is no longer flagged has its auto-block cleared.

        Returns the new overrides map (also written to the repository).
        """
        existing = await self._repo.get_tool_overrides(path)
        new_overrides = self._scan_tool_overrides(existing, raw_output)
        await self._repo.replace_tool_overrides(path, new_overrides)
        return new_overrides

    @classmethod
    def _scan_tool_overrides(
        cls,
        existing: dict[str, Any],
        raw_output: dict[str, Any],
    ) -> dict[str, Any]:
        """Reconcile findings against the current admin decisions."""
        unsafe = cls._extract_unsafe_tools(raw_output)

        new_overrides: dict[str, Any] = {}

        # 1. Carry over every admin decision untouched.
        for tool_name, entry in existing.items():
            if isinstance(entry, dict) and entry.get("source") == "admin":
                new_overrides[tool_name] = entry

        # 2. Auto-block currently-flagged tools that have no admin decision.
        now = datetime.now(UTC).isoformat()
        for tool_name, reason in unsafe.items():
            if tool_name in new_overrides:
                continue  # admin already decided; leave it alone
            new_overrides[tool_name] = ToolOverride(
                blocked=True,
                source="security_scan",
                reason=reason,
                updated_at=now,
                updated_by="system",
            ).model_dump()

        # Anything previously auto-blocked but no longer flagged simply is not
        # carried forward, which clears the block.
        return new_overrides

    @classmethod
    def _scan_changes(
        cls,
        current: dict[str, Any],
        result: SecurityScanResult,
        config: SecurityScanConfig,
        previous_scan: dict | None,
    ) -> dict[str, Any]:
        """Release the hold together with every restriction from the verdict."""
        changes: dict[str, Any] = {"pending_route_scan_id": None}
        tags = list(current.get("tags") or [])
        if result.is_safe:
            # Only a manual rescan clears an earlier warning. A first
            # registration must retain tags supplied by the registrant.
            if previous_scan is not None:
                remaining = tags_after_passing_scan(tags, previous_scan)
                if remaining is not None:
                    changes["tags"] = remaining
        elif config.add_security_pending_tag and SECURITY_PENDING_TAG not in tags:
            changes["tags"] = [*tags, SECURITY_PENDING_TAG]

        if not config.block_unsafe_servers:
            return changes
        if config.allow_unsafe_servers and not result.scan_failed:
            changes["tool_overrides"] = cls._scan_tool_overrides(
                current.get("tool_overrides") or {}, result.raw_output
            )
        if (
            not result.is_safe
            and (not result.scan_failed or config.block_on_scan_failure)
            and not changes.get("tool_overrides")
        ):
            changes["is_enabled"] = False
        return changes

    async def finish_route_scan(
        self,
        path: str,
        scanned: dict[str, Any],
        result: SecurityScanResult,
        config: SecurityScanConfig,
        previous_scan: dict | None = None,
    ) -> bool | None:
        """Atomically apply a held scan. Return disabled, or None for a stale result.

        Retry a concurrent health or admin edit against the latest tags and
        overrides. Another scan, a delete or a URL change invalidates this scan.
        """
        from ..core.nginx_service import nginx_reload_scheduler

        for _ in range(5):
            current = await self._repo.get(path)
            if (
                not current
                or current.get("proxy_pass_url") != scanned.get("proxy_pass_url")
                or not current.get("pending_route_scan_id")
                or current["pending_route_scan_id"] != scanned.get("pending_route_scan_id")
            ):
                return None
            changes = self._scan_changes(current, result, config, previous_scan)
            if await self._repo.update(
                path,
                changes,
                updated_fields=list(changes),
                expected_updated_at=current["updated_at"],
            ):
                # Reflect the committed verdict in the completion webhook.
                scanned.update(changes)
                scanned.pop("pending_route_scan_id")
                scanned["security_scan_pending"] = False
                # A disable must also flush any pre-existing route.
                nginx_reload_scheduler.mark_dirty()
                try:
                    fresh = await self.get_server_info(path)
                    if fresh:
                        await self._search_repo.index_server(
                            path, fresh, fresh.get("is_enabled", False)
                        )
                except Exception:
                    logger.exception("Could not index server after registration scan for %s", path)
                return changes.get("is_enabled") is False
        raise RuntimeError("Concurrent server updates prevented scan completion")

    async def get_server_info(
        self,
        path: str,
        include_credentials: bool = False,
    ) -> dict[str, Any] | None:
        """Get server information by path - queries repository directly.

        Args:
            path: Server path (e.g., "/my-server").
            include_credentials: If True, include encrypted credentials in result.
                Set to True only for internal callers like health checks.

        Returns:
            Server info dict, or None if not found.
        """
        result = await self._repo.get(path)
        if result:
            return self._prepare_server_dict(result, include_credentials)
        return None

    async def get_all_servers(
        self,
        include_inactive: bool = False,
        include_credentials: bool = False,
        exclude_tool_list: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """
        Get all registered servers.

        Args:
            include_inactive: If True, include inactive server versions (default False)
            include_credentials: If True, include encrypted credentials in result
            exclude_tool_list: If True, omit the heavy tool_list field (DB-side
                projection) for callers that only need metadata. num_tools is
                unaffected.

        Returns:
            Dict of all servers
        """
        # Query repository directly instead of using cache
        all_servers = await self._repo.list_all(exclude_tool_list=exclude_tool_list)

        # Apply read-time migration and credential stripping as fresh projections.
        all_servers = {
            path: self._prepare_server_dict(server_info, include_credentials)
            for path, server_info in all_servers.items()
        }

        # Filter out inactive servers (non-default versions) unless requested
        if not include_inactive:
            all_servers = {
                path: server_info
                for path, server_info in all_servers.items()
                if server_info.get("is_active", True)  # Default to True for backward compatibility
            }

        return without_hidden_records(all_servers)

    async def get_servers_paginated(
        self,
        skip: int = 0,
        limit: int = 100,
        exclude_tool_list: bool = False,
        metadata_paths: list[str] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Get a page of servers with total count.

        Used for unrestricted users (admins) where DB-level pagination
        is correct because no servers are filtered out by access control.

        Note: list_paginated and count are separate DB calls, so total_count
        may be slightly inconsistent if servers are added/removed between calls.
        This is standard for offset-based pagination.

        Args:
            skip: Number of servers to skip.
            limit: Maximum number of servers to return.
            exclude_tool_list: If True, omit the heavy tool_list field for
                callers that only need metadata. num_tools is unaffected.
            metadata_paths: If provided, project metadata to only these paths
                at the DB level (Issue #1277).

        Returns:
            Tuple of (servers dict for the requested page, total count of all servers).
        """
        servers = await self._repo.list_paginated(
            skip=skip,
            limit=limit,
            exclude_tool_list=exclude_tool_list,
            metadata_paths=metadata_paths,
        )
        total = await self._repo.count()

        # Apply read-time migration and credential stripping as fresh projections.
        servers = {
            path: self._prepare_server_dict(server_info, include_credentials=False)
            for path, server_info in servers.items()
        }

        # Filter out inactive servers (non-default versions)
        servers = {
            path: server_info
            for path, server_info in servers.items()
            if server_info.get("is_active", True)
        }

        # While OpenAPI MCP servers are off, their records are hidden. Filter by
        # path: metadata_paths can project the ownership marker away. A page
        # that held hidden records comes back short; the total stays exact.
        if not openapi_mcp_feature_on():
            hidden = await self._repo.list_openapi_managed_paths()
            if hidden:
                servers = {path: info for path, info in servers.items() if path not in hidden}
                total = max(0, total - len(hidden))

        return servers, total

    async def count_servers(self) -> int:
        """Return the total number of server documents.

        Counts all documents (including inactive version docs), so it may be
        marginally higher than len(get_all_servers()). Intended for cheap
        totals like log/metric context, not exact active-server counts.

        Returns:
            Total document count from the repository.
        """
        return await self._repo.count()

    async def get_filtered_servers(
        self,
        accessible_servers: list[str],
        include_inactive: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """
        Get servers filtered by user's accessible servers list.

        Args:
            accessible_servers: List of server names the user can access
            include_inactive: If True, include inactive server versions (default False)

        Returns:
            Dict of servers the user is authorized to see
        """
        if not accessible_servers:
            logger.debug("User has no accessible servers, returning empty dict")
            return {}

        # Wildcard access — return all servers (non-admin with server: '*')
        if "*" in accessible_servers:
            logger.debug("Wildcard access detected in accessible_servers, returning all servers")
            return await self.get_all_servers(include_inactive=include_inactive)

        # Query repository directly instead of using cache
        all_servers = await self._repo.list_all()

        # Apply read-time migration and credential stripping as fresh projections.
        all_servers = {
            path: self._prepare_server_dict(server_info, include_credentials=False)
            for path, server_info in all_servers.items()
        }

        # Filter out inactive servers (non-default versions) unless requested
        if not include_inactive:
            all_servers = {
                path: server_info
                for path, server_info in all_servers.items()
                if server_info.get("is_active", True)  # Default to True for backward compatibility
            }

        logger.info(
            f"DEBUG: get_filtered_servers called with accessible_servers: {accessible_servers}"
        )
        logger.info(f"DEBUG: Available registered servers paths: {list(all_servers.keys())}")

        filtered_servers = {}
        for path, server_info in all_servers.items():
            server_name = server_info.get("server_name", "")
            # Extract technical name from path (remove leading and trailing slashes)
            technical_name = path.strip("/")
            logger.info(
                f"DEBUG: Checking server path='{path}', server_name='{server_name}', technical_name='{technical_name}' against accessible_servers"
            )

            # Check if user has access to this server using technical name
            if technical_name in accessible_servers:
                filtered_servers[path] = server_info
                logger.info(f"DEBUG: ✓ User has access to server: {technical_name} ({server_name})")
            else:
                logger.info(
                    f"DEBUG: ✗ User does not have access to server: {technical_name} ({server_name})"
                )

        logger.info(
            f"Filtered {len(filtered_servers)} servers from {len(all_servers)} total servers"
        )
        return without_hidden_records(filtered_servers)

    async def get_all_servers_with_permissions(
        self,
        accessible_servers: list[str] | None = None,
        exclude_tool_list: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """
        Get servers with optional filtering based on user permissions.

        Args:
            accessible_servers: Optional list of server names the user can access.
                               If None, returns all servers (admin access).
            exclude_tool_list: If True, omit the heavy tool_list field for
                callers that only need metadata. num_tools is unaffected.

        Returns:
            Dict of servers the user is authorized to see
        """
        if accessible_servers is None:
            # Admin access - return all servers
            logger.debug("Admin access - returning all servers")
            return await self.get_all_servers(exclude_tool_list=exclude_tool_list)
        elif "*" in accessible_servers:
            # Wildcard access — return all servers (non-admin with server: '*')
            logger.debug("Wildcard access detected in accessible_servers, returning all servers")
            return await self.get_all_servers(exclude_tool_list=exclude_tool_list)
        else:
            # Filtered access - fetch only the accessible servers via a targeted
            # query instead of scanning the full collection.
            logger.debug(
                f"Filtered access - returning servers accessible to user: {accessible_servers}"
            )

            # Build candidate _id paths covering the slash variants the caller
            # may supply ("currenttime", "/currenttime", "/currenttime/"). The
            # $in query only matches existing docs, so extra candidates are
            # harmless and version docs ({path}:{version}) never match.
            candidate_paths: list[str] = []
            for accessible_server in accessible_servers:
                normalized = accessible_server.strip("/")
                if not normalized:
                    continue
                candidate_paths.extend(
                    [f"/{normalized}", f"/{normalized}/", normalized, f"{normalized}/"]
                )

            filtered_servers = await self._repo.list_by_ids(candidate_paths)

            # Apply read-time migration and credential stripping as fresh projections.
            filtered_servers = {
                path: self._prepare_server_dict(server_info, include_credentials=False)
                for path, server_info in filtered_servers.items()
            }
            if exclude_tool_list:
                for server_info in filtered_servers.values():
                    server_info.pop("tool_list", None)

            # Filter out inactive servers (non-default versions) for parity with
            # get_all_servers; defaults to True for backward compatibility.
            filtered_servers = {
                path: server_info
                for path, server_info in filtered_servers.items()
                if server_info.get("is_active", True)
            }

            logger.info(
                f"Filtered access: fetched {len(filtered_servers)} servers "
                f"for {len(accessible_servers)} accessible entries"
            )
            return without_hidden_records(filtered_servers)

    async def user_can_access_server_path(self, path: str, accessible_servers: list[str]) -> bool:
        """
        Check if user can access a specific server by path.

        Args:
            path: Server path to check
            accessible_servers: List of server names the user can access

        Returns:
            True if user can access the server, False otherwise
        """
        server_info = await self.get_server_info(path)
        if not server_info:
            return False
        return path_in_accessible_servers(path, accessible_servers)

    async def is_service_enabled(self, path: str) -> bool:
        """Check if a service is enabled."""
        return await self._repo.get_state(path)

    async def get_enabled_services(self) -> list[str]:
        """Get list of enabled service paths - queries repository directly.

        Only returns active versions for health checks. Inactive versions
        (those with is_active=False) are skipped since health checks should
        only run on the currently active version of each server.
        """
        # OpenAPI MCP records have no backend while the feature is off, so no
        # gateway route or health check is built for them.
        all_servers = without_hidden_records(await self._repo.list_all())
        enabled_paths = []

        # Extract state from list_all() response instead of N+1 queries
        for path, server_info in all_servers.items():
            if not server_info.get("is_enabled", False):
                continue

            # Skip inactive versions - only health check active versions
            # Servers without version_group are single-version (implicitly active)
            # Servers with version_group but is_active=False are inactive versions
            if server_info.get("version_group") and not server_info.get("is_active", True):
                continue

            enabled_paths.append(path)

        return enabled_paths

    async def reload_state_from_disk(self):
        """Reload service state from repository."""
        logger.info("Reloading service state from repository...")

        previous_enabled_services = set(await self.get_enabled_services())

        # Reload from repository
        await self._repo.load_all()

        current_enabled_services = set(await self.get_enabled_services())

        if previous_enabled_services != current_enabled_services:
            logger.info(
                f"Service state changes detected: {len(previous_enabled_services)} -> {len(current_enabled_services)} enabled services"
            )

            from ..core.nginx_service import nginx_reload_scheduler

            nginx_reload_scheduler.mark_dirty()
        else:
            logger.info("No service state changes detected after reload")

    async def update_rating(
        self,
        path: str,
        username: str,
        rating: int,
    ) -> float:
        """
        Log a user rating for a server. If the user has already rated, update their rating.

        Args:
            path: server path
            username: The user who submitted rating
            rating: integer between 1-5

        Return:
            Updated average rating

        Raises:
            ValueError: If server not found or invalid rating
        """
        from . import rating_service

        # Query repository directly instead of using cache
        server_info = await self._repo.get(path)
        if not server_info:
            logger.error(f"Cannot update server at path '{path}': not found")
            raise ValueError(f"Server not found at path: {path}")

        # Validate rating using shared service
        rating_service.validate_rating(rating)

        # Ensure rating_details is a list
        if "rating_details" not in server_info or server_info["rating_details"] is None:
            server_info["rating_details"] = []

        # Update rating details using shared service
        updated_details, is_new_rating = rating_service.update_rating_details(
            server_info["rating_details"], username, rating
        )
        server_info["rating_details"] = updated_details

        # Calculate average rating using shared service
        server_info["num_stars"] = rating_service.calculate_average_rating(
            server_info["rating_details"]
        )

        # Save to repository
        await self._repo.update(path, server_info)

        logger.info(
            f"Updated rating for server {path}: user {username} rated {rating}, "
            f"new average: {server_info['num_stars']:.2f}"
        )
        return server_info["num_stars"]

    async def remove_server_fields(self, path: str, fields: list[str]) -> None:
        """Actually DELETE fields from a server document.

        ``update_server`` issues ``{"$set": doc}`` -- a partial merge -- so popping a
        key from the in-memory dict only omits it from ``$set`` and leaves the stored
        value in place. That is deliberate for the merge semantics other callers rely
        on, but it means "clear this credential" cannot be expressed by popping: the
        ciphertext survives, and switching the scheme back later silently reactivates
        it. Use this when a field must genuinely go, and note it is a SEPARATE write
        from the ``update_server`` that reshaped the rest of the record.
        """
        for field in fields:
            await self._repo.update_field(path, field, None)

    async def remove_server(self, path: str) -> bool:
        """Remove a server and all its version documents from the registry.

        Deletes the active document and any inactive version documents
        with IDs matching `{path}:{version}` (e.g., /context7:v2.0.0).

        Removes the search embedding before deleting source documents so a
        failed vector removal does not leave an orphan (issue #1145).

        Args:
            path: Server base path (e.g., "/context7")

        Returns:
            True if at least one document was deleted
        """
        from .search_index_cleanup import remove_from_search_index_with_retry

        # Read the designation BEFORE anything is deleted. It is the only record of which
        # vault address holds the borrowed token, and it dies with the server document.
        # Needs include_credentials so the oauth_discovery block is present at all.
        existing = await self.get_server_info(path, include_credentials=True)
        prior_disc = (existing or {}).get("oauth_discovery") or {}

        if not await remove_from_search_index_with_retry(
            self._search_repo,
            path,
            entity_type="mcp_server",
        ):
            logger.error(
                "Aborting server delete for %s: search index removal failed",
                path,
            )
            return False

        deleted_count = await self._repo.delete_with_versions(path)
        if deleted_count > 0:
            # Drop the in-process backend-OAuth bearer and its single-flight lock.
            # Nothing else prunes them, so without this a deleted server's live access
            # token stays resident in memory until the process restarts.
            from registry.core.backend_oauth import invalidate as invalidate_backend_oauth

            invalidate_backend_oauth(path)
            # Revoke the delegated credential a discovery designation was borrowing.
            # This lives here rather than in the delete ROUTES because eight call sites
            # reach this method -- two API routes plus six federation/reconciliation
            # paths -- and the residue is not a recoverable orphan: discovery entries are
            # deliberately absent from the consenting user's Connected Accounts, and the
            # designation that named the address is gone with the document, so nothing
            # can find it afterwards.
            from .discovery_credential import revoke_discovery_credential

            await revoke_discovery_credential(path, prior_disc)
        return deleted_count > 0

    async def add_server_version(
        self,
        path: str,
        version: str,
        proxy_pass_url: str,
        status: str = "stable",
        is_default: bool = False,
        mcp_endpoint: str | None = None,
    ) -> bool:
        """
        Add a new version to an existing server.

        Uses the separate-documents design where each version is a separate document:
        - Active version uses `_id: "{path}"`
        - Inactive versions use `_id: "{path}:{version}"`

        Args:
            path: Server path (e.g., "/context7")
            version: Version identifier (e.g., "v2.0.0")
            proxy_pass_url: Backend URL for this version
            status: Version status (stable, deprecated, beta)
            is_default: Set this as the default version

        Returns:
            True if version added successfully

        Raises:
            ValueError: If server not found or version already exists
            UrlValidationError: If proxy_pass_url fails SSRF/scheme validation
        """
        # Fail-closed URL validation before persisting a new version's backend.
        if proxy_pass_url:
            validate_proxy_pass_url(proxy_pass_url, server_path=path)

        # Get active server document
        active_server = await self._repo.get(path)
        if not active_server:
            raise ValueError(f"Server not found: {path}")
        # A version of an OpenAPI MCP server would point somewhere other than its
        # hub, and a version of an ordinary server may not point at the container.
        check_openapi_ownership({**active_server, "proxy_pass_url": proxy_pass_url})

        # Derive version_group from path (e.g., "/context7" -> "context7")
        version_group = path.strip("/").replace("/", "-")

        # Initialize version metadata on active server if first multi-version setup
        if not active_server.get("version_group"):
            active_server["version"] = active_server.get("version", "v1.0.0")
            active_server["is_active"] = True
            active_server["version_group"] = version_group
            active_server["other_version_ids"] = []
            await self._repo.update(path, active_server)

        # Check if version already exists
        new_version_id = make_version_id(path, version)
        existing_inactive = await self._repo.get(new_version_id)
        if existing_inactive:
            raise ValueError(f"Version {version} already exists for server {path}")

        # Check if version matches active version
        if active_server.get("version") == version:
            raise ValueError(f"Version {version} already exists as active version")

        # Create new version document (inactive by default)
        new_version_doc = {
            "path": new_version_id,
            "server_name": active_server.get("server_name"),
            "version": version,
            "proxy_pass_url": proxy_pass_url,
            "mcp_endpoint": mcp_endpoint,
            "status": status,
            "is_active": False,
            "version_group": version_group,
            "active_version_id": path,
            "description": active_server.get("description", ""),
            "tags": active_server.get("tags", []),
            "supported_transports": active_server.get("supported_transports", []),
            "is_enabled": active_server.get("is_enabled", False),
        }

        # Create the new version document
        result = await self._repo.create(new_version_doc)

        if result:
            # Update active server's other_version_ids
            other_versions = active_server.get("other_version_ids", [])
            other_versions.append(new_version_id)
            active_server["other_version_ids"] = other_versions
            await self._repo.update(path, active_server)

            # If is_default, swap this to be the active version
            if is_default:
                await self.set_default_version(path, version)

            # Regenerate nginx config
            await self._regenerate_nginx_config()
            logger.info(f"Added version {version} to server {path}")

        return result

    async def remove_server_version(self, path: str, version: str) -> bool:
        """
        Remove a version from a server.

        Uses separate-documents design: deletes the inactive version document.

        Args:
            path: Server path
            version: Version to remove

        Returns:
            True if version removed successfully

        Raises:
            ValueError: If server not found, version not found, or trying to remove active
        """
        # Get active server document
        active_server = await self._repo.get(path)
        if not active_server:
            raise ValueError(f"Server not found: {path}")

        # Cannot remove active version
        if active_server.get("version") == version:
            raise ValueError(
                f"Cannot remove active version {version}. Set a new active version first."
            )

        # Check if this is a single-version server
        if not active_server.get("version_group"):
            raise ValueError(f"Server {path} has no versions to remove")

        # Find and remove the inactive version document
        version_id = make_version_id(path, version)
        inactive_version = await self._repo.get(version_id)
        if not inactive_version:
            raise ValueError(f"Version {version} not found for server {path}")

        # Delete the inactive version document
        result = await self._repo.delete(version_id)

        if result:
            # Update active server's other_version_ids
            other_versions = active_server.get("other_version_ids", [])
            if version_id in other_versions:
                other_versions.remove(version_id)
                active_server["other_version_ids"] = other_versions
                await self._repo.update(path, active_server)

            await self._regenerate_nginx_config()
            logger.info(f"Removed version {version} from server {path}")

        return result

    async def set_default_version(self, path: str, version: str) -> bool:
        """
        Set the default (active) version for a server.

        Uses separate-documents design: swaps documents by:
        1. Current active becomes inactive with _id: "{path}:{current_version}"
        2. Target inactive becomes active with _id: "{path}"

        Args:
            path: Server path
            version: Version to set as active

        Returns:
            True if swap successful

        Raises:
            ValueError: If server or version not found
        """
        # Get current active document - try with and without trailing slash
        current_active = await self._repo.get(path)
        if not current_active and not path.endswith("/"):
            path_with_slash = path + "/"
            current_active = await self._repo.get(path_with_slash)
            if current_active:
                path = path_with_slash
                logger.debug(f"Normalized path to {path} (added trailing slash)")
        if not current_active:
            raise ValueError(f"Server not found: {path}")

        current_version = current_active.get("version", "v1.0.0")

        # If already active, nothing to do
        if current_version == version:
            logger.info(f"Version {version} is already the active version")
            return True

        # Check if this is a single-version server
        if not current_active.get("version_group"):
            raise ValueError(f"Server {path} has no other versions configured")

        # Find target inactive version
        target_version_id = make_version_id(path, version)
        target_inactive = await self._repo.get(target_version_id)
        if not target_inactive:
            # List available versions
            other_version_ids = current_active.get("other_version_ids", [])
            available = [vid.split(":")[-1] for vid in other_version_ids]
            raise ValueError(f"Version {version} not found. Available: {available}")

        # Prepare new active doc (target becomes active with original path)
        new_active = {**target_inactive}
        new_active["path"] = path
        new_active["is_active"] = True
        new_active.pop("active_version_id", None)
        # Update other_version_ids: remove target, add current
        other_versions = list(current_active.get("other_version_ids", []))
        if target_version_id in other_versions:
            other_versions.remove(target_version_id)
        new_inactive_id = f"{path}:{current_version}"
        other_versions.append(new_inactive_id)
        new_active["other_version_ids"] = other_versions

        # Prepare new inactive doc (current becomes inactive with compound id)
        new_inactive = {**current_active}
        new_inactive["path"] = new_inactive_id
        new_inactive["is_active"] = False
        new_inactive["active_version_id"] = path
        new_inactive.pop("other_version_ids", None)

        # Gateway-proxy SSRF layer 2: the promoted version's proxy_pass_url becomes
        # the live effective target. If the promoted doc is proxied, resolve+validate
        # it (a version added earlier bypassed the register/update check) and pin the
        # IPs before it goes active. Rejects promoting a version whose target now
        # resolves to a metadata/private IP.
        if new_active.get("is_proxied"):
            from ..schemas.proxy_mixin import validate_and_pin_proxy_target

            pin = await validate_and_pin_proxy_target("mcp_server", new_active)
            if pin:
                new_active["proxy_resolved_ips"] = pin["proxy_resolved_ips"]
                new_active["proxy_target_host"] = pin["proxy_target_host"]

        # Execute swap: delete old docs, insert new docs
        await self._repo.delete(path)
        await self._repo.delete(target_version_id)
        await self._repo.create(new_active)
        await self._repo.create(new_inactive)

        # Update search index: re-index with new active version
        try:
            is_enabled = new_active.get("is_enabled", False)
            await self._search_repo.index_server(path, new_active, is_enabled)
            logger.info(f"Updated search index for {path} with version {version}")
        except Exception as e:
            logger.error(f"Failed to update search index after version swap: {e}")

        await self._regenerate_nginx_config()
        logger.info(f"Swapped active version from {current_version} to {version} for {path}")

        # Trigger an immediate health check for the newly active version
        try:
            from ..health.service import health_service

            asyncio.create_task(health_service.perform_immediate_health_check(path))
            logger.info(
                f"Triggered background health check for {path} after version swap to {version}"
            )
        except Exception as e:
            logger.error(f"Failed to trigger health check after version swap for {path}: {e}")

        return True

    async def get_server_versions(self, path: str) -> dict[str, Any]:
        """
        Get all versions for a server.

        Uses separate-documents design: queries by version_group.

        Args:
            path: Server path

        Returns:
            Dictionary with version information

        Raises:
            ValueError: If server not found
        """
        # Get active server
        active_server = await self._repo.get(path)
        if not active_server:
            raise ValueError(f"Server not found: {path}")

        # Single-version server (no version_group)
        if not active_server.get("version_group"):
            return {
                "path": path,
                "default_version": active_server.get("version", "v1.0.0"),
                "versions": [
                    {
                        "version": active_server.get("version", "v1.0.0"),
                        "proxy_pass_url": active_server.get("proxy_pass_url"),
                        "status": "stable",
                        "is_default": True,
                    }
                ],
            }

        # Build versions list from active + inactive documents
        versions = []

        # Add active version
        versions.append(
            {
                "version": active_server.get("version"),
                "proxy_pass_url": active_server.get("proxy_pass_url"),
                "status": active_server.get("status", "stable"),
                "is_default": True,
                "description": active_server.get("description"),
            }
        )

        # Add inactive versions
        other_version_ids = active_server.get("other_version_ids", [])
        for version_id in other_version_ids:
            inactive_doc = await self._repo.get(version_id)
            if inactive_doc:
                versions.append(
                    {
                        "version": inactive_doc.get("version"),
                        "proxy_pass_url": inactive_doc.get("proxy_pass_url"),
                        "status": inactive_doc.get("status", "stable"),
                        "is_default": False,
                        "description": inactive_doc.get("description"),
                    }
                )

        return {"path": path, "default_version": active_server.get("version"), "versions": versions}

    async def _regenerate_nginx_config(self) -> None:
        """Signal nginx config needs regeneration (debounced)."""
        from ..core.nginx_service import nginx_reload_scheduler

        nginx_reload_scheduler.mark_dirty()


# Global service instance
server_service = ServerService()
