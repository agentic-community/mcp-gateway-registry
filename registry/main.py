#!/usr/bin/env python3
"""
MCP Gateway Registry - Modern FastAPI Application

A clean, domain-driven FastAPI app for managing MCP (Model Context Protocol) servers.
This main.py file serves as the application coordinator, importing and registering
domain routers while handling core app configuration.
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

# Import datetime for uptime tracking
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from registry.api.agent_routes import router as agent_router
from registry.api.ans_routes import router as ans_router
from registry.api.auth0_m2m_routes import router as auth0_m2m_router
from registry.api.config_routes import router as config_router
from registry.api.custom_entity_routes import router as custom_entity_router
from registry.api.custom_type_routes import router as custom_type_router
from registry.api.egress_auth_routes import router as egress_auth_router
from registry.api.egress_oauth_facade_routes import router as egress_oauth_facade_router
from registry.api.embeddings_admin_routes import router as embeddings_admin_router
from registry.api.export_routes import router as export_router
from registry.api.federation_export_routes import router as federation_export_router
from registry.api.federation_routes import router as federation_router
from registry.api.iam_user_groups_routes import router as iam_user_groups_router
from registry.api.internal_routes import router as internal_router
from registry.api.log_routes import router as log_router
from registry.api.m2m_management_routes import router as m2m_management_router
from registry.api.management_routes import router as management_router
from registry.api.okta_m2m_routes import router as okta_m2m_router
from registry.api.openapi_server_routes import router as openapi_server_router
from registry.api.ownership_routes import router as ownership_admin_router
from registry.api.peer_management_routes import router as peer_management_router
from registry.api.public_record_routes import router as public_record_router
from registry.api.rate_limit_routes import router as rate_limit_router
from registry.api.registry_management_routes import router as registry_management_router
from registry.api.registry_routes import router as registry_router
from registry.api.search_routes import router as search_router
from registry.api.server_routes import router as servers_router
from registry.api.skill_routes import router as skill_router
from registry.api.system_routes import router as system_router
from registry.api.system_routes import set_server_start_time
from registry.api.tool_access_routes import router as tool_access_router
from registry.api.virtual_server_routes import router as virtual_server_router
from registry.api.wellknown_routes import cimd_router
from registry.api.wellknown_routes import router as wellknown_router

# Import audit logging
from registry.audit import AuditLogger, add_audit_middleware
from registry.audit.routes import router as audit_router
from registry.audit.service import enforce_durable_audit_sink

# Import auth dependencies
from registry.auth.asset_permissions import can_view_all
from registry.auth.dependencies import (
    nginx_proxied_auth,
)

# Import domain routers
from registry.auth.ownership import (
    caller_owner_id,
    caller_owner_provider,
    current_id_match_mode,
)
from registry.auth.routes import router as auth_router
from registry.auth.session_cookie import SessionCookieIsolationMiddleware

# Import core configuration
from registry.core.aws_credential_posture import log_aws_credential_posture
from registry.core.config import (
    InternalDeploymentType,
    RegistryMode,
    _print_config_warning_banner,
    _validate_mode_combination,
    apply_openapi_mcp_mode_gate,
    log_tab_visibility_warnings,
    print_a2a_reverse_proxy_mode_banner,
    print_embeddings_extra_headers_inert_banner,
    print_keycloak_registration_upgrade_banner,
    settings,
)
from registry.core.metrics import DEPLOYMENT_MODE_INFO
from registry.core.nginx_service import PROXY_ROUTE_PREFIXES, nginx_service
from registry.core.telemetry import (
    initialize_telemetry,
    send_startup_ping,
    start_heartbeat_scheduler,
    stop_heartbeat_scheduler,
)
from registry.health.routes import router as health_router
from registry.health.service import health_service

# Import metrics + registry mode middleware
from registry.metrics.middleware import RegistryMetricsMiddleware
from registry.middleware.mcp_www_authenticate import WWWAuthenticateMiddleware
from registry.middleware.mode_filter import RegistryModeMiddleware
from registry.repositories.factory import get_search_repository
from registry.services.agent_service import agent_service
from registry.services.peer_federation_service import get_peer_federation_service
from registry.services.peer_sync_scheduler import get_peer_sync_scheduler
from registry.services.scanner_llm_analyzer import (
    print_llm_analyzer_unavailable_banner,
)

# Import services for initialization
from registry.services.server_service import server_service
from registry.utils.branding_files import (
    BRANDING_PATH_SEGMENT,
    DEFAULT_BRANDING_FILES,
    BrandingFileRefusedError,
    branding_content_type,
    branding_response_headers,
    read_branding_file,
)
from registry.utils.index_html import (
    MAX_TEMPLATE_CHARS,
    check_root_path,
    read_branded_icons,
    render_index_html,
)

# Server start time tracking moved to registry/api/system_routes.py
# Setup logging using shared module (RotatingFileHandler + optional MongoDB)
from registry.utils.logging_setup import setup_logging as _setup_logging

# Import version
from registry.version import __version__

log_file_path = _setup_logging(service_name="registry")
logger = logging.getLogger(__name__)
logger.info(f"Logging configured. Writing to file: {log_file_path}")


def _resolve_internal_deployment_classification() -> None:
    """Apply the internal-deployment default/correction rules at startup.

    Rules (see issue #1216):
      - internal_only_deployment is False -> internal_deployment_type forced to NONE
        (warn if a non-none type was supplied, since it would be misleading).
      - internal_only_deployment is True and type is NONE -> default to DEV.

    Uses object.__setattr__ because Settings is frozen at runtime, mirroring the
    deployment-mode correction below.
    """
    is_internal = settings.internal_only_deployment
    current_type = settings.internal_deployment_type

    if not is_internal:
        if current_type != InternalDeploymentType.NONE:
            logger.warning(
                "INTERNAL_DEPLOYMENT_TYPE=%s ignored because INTERNAL_ONLY_DEPLOYMENT "
                "is false; forcing to 'none'.",
                current_type.value,
            )
            object.__setattr__(settings, "internal_deployment_type", InternalDeploymentType.NONE)
        return

    if current_type == InternalDeploymentType.NONE:
        logger.info("INTERNAL_ONLY_DEPLOYMENT is true with no type set; defaulting to 'dev'.")
        object.__setattr__(settings, "internal_deployment_type", InternalDeploymentType.DEV)


def _log_startup_configuration() -> None:
    """Log startup configuration with clear formatting."""
    logger.info("=" * 60)
    logger.info("Registry starting with:")
    logger.info(f"  - DEPLOYMENT_MODE: {settings.deployment_mode.value}")
    logger.info(f"  - REGISTRY_MODE: {settings.registry_mode.value}")
    logger.info(f"  - INTERNAL_ONLY_DEPLOYMENT: {settings.internal_only_deployment}")
    logger.info(f"  - INTERNAL_DEPLOYMENT_TYPE: {settings.internal_deployment_type.value}")
    logger.info(f"  - Nginx updates: {'ENABLED' if settings.nginx_updates_enabled else 'DISABLED'}")

    # Log what's disabled based on registry mode
    if settings.registry_mode == RegistryMode.SKILLS_ONLY:
        logger.info("  - Running in skills-only mode:")
        logger.info("    - MCP servers API: DISABLED")
        logger.info("    - A2A agents API: DISABLED")
        logger.info("    - Federation API: DISABLED")
        logger.info("    - Skills API: ENABLED")
    elif settings.registry_mode == RegistryMode.MCP_SERVERS_ONLY:
        logger.info("  - Running in mcp-servers-only mode:")
        logger.info("    - MCP servers API: ENABLED")
        logger.info("    - A2A agents API: DISABLED")
        logger.info("    - Skills API: DISABLED")
        logger.info("    - Federation API: DISABLED")
    elif settings.registry_mode == RegistryMode.AGENTS_ONLY:
        logger.info("  - Running in agents-only mode:")
        logger.info("    - A2A agents API: ENABLED")
        logger.info("    - MCP servers API: DISABLED")
        logger.info("    - Skills API: DISABLED")
        logger.info("    - Federation API: DISABLED")

    logger.info("=" * 60)

    # A dangerous toggle: on, every search query a user types is written to the logs.
    # Warn so it is not left enabled after a debugging session (issue #1752).
    if settings.search_log_query_text:
        logger.warning(
            "SEARCH_LOG_QUERY_TEXT is enabled. Raw user search queries are being "
            "written to the logs. Disable this outside of debugging."
        )

    # Nudge operators about recommended-but-optional settings left unset (e.g. the
    # egress credential encryption key when the vault is enabled). Same source of
    # truth as the recommended-config metric and the System Config UI badge.
    from registry.core.recommended_config import log_recommended_config_warnings

    log_recommended_config_warnings(settings)


def _initialize_deployment_metrics() -> None:
    """Initialize deployment mode Prometheus metrics.

    The DEPLOYMENT_MODE_INFO call is preserved for backward compatibility
    with the legacy Prometheus Gauge API, but is now a no-op shim. The OTel
    ObservableGauge in registry.observability.meters reads the current
    deployment mode on every export cycle.
    """
    DEPLOYMENT_MODE_INFO.labels(
        deployment_mode=settings.deployment_mode.value, registry_mode=settings.registry_mode.value
    ).set(1)


def _endpoint_is_localhost(url: str) -> bool:
    """Return True if the URL host is 127.0.0.1, ::1, or localhost."""
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _log_otel_state() -> None:
    """Emit a single startup log line describing OTel SDK + legacy-flag state.

    Issue #1122: lets operators see at a glance whether OTel emission is
    active, which OTLP endpoint is configured, the export interval, and
    whether the legacy HTTP POST path is also enabled. Also warns at startup
    if the OTLP endpoint uses HTTP to a non-localhost host (telemetry would
    be unencrypted in transit).
    """
    try:
        from opentelemetry import metrics
    except ImportError:
        logger.debug("opentelemetry not installed; skipping OTel state log")
        return

    provider = metrics.get_meter_provider()
    provider_name = type(provider).__name__
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    legacy = settings.metrics_legacy_http_post
    interval_ms = settings.otel_metric_export_interval_ms

    if "NoOp" in provider_name or "Default" in provider_name or "Proxy" in provider_name:
        logger.warning(
            "OTel metrics DISABLED (provider=%s). Set OTEL_EXPORTER_OTLP_ENDPOINT "
            "or OTEL_EXPORTER_PROMETHEUS_HOST to enable. Legacy HTTP POST: %s.",
            provider_name,
            legacy,
        )
        return

    logger.info(
        "OTel metrics enabled (provider=%s, endpoint=%s, interval_ms=%s, legacy_http_post=%s)",
        provider_name,
        otlp_endpoint,
        interval_ms,
        legacy,
    )

    if otlp_endpoint.startswith("http://") and not _endpoint_is_localhost(otlp_endpoint):
        logger.warning(
            "OTEL_EXPORTER_OTLP_ENDPOINT uses http:// to a non-localhost host (%s). "
            "Telemetry will be UNENCRYPTED in transit. Use https:// in production.",
            otlp_endpoint,
        )


# Stats and deployment detection functions moved to registry/api/system_routes.py


async def _sync_agentcore_on_startup(
    federation_config: Any,
    server_service: Any,
) -> None:
    """Sync records from AWS Agent Registry on startup.

    Fetches all records from configured AgentCore registries,
    registers them locally, and reconciles stale records.

    Args:
        federation_config: FederationConfig with agentcore settings
        server_service: ServerService for server registration
    """
    from registry.repositories.factory import (
        get_agent_repository,
        get_server_repository,
        get_skill_repository,
    )
    from registry.schemas.agent_models import AgentCard
    from registry.schemas.proxy_mixin import strip_proxy_fields
    from registry.schemas.skill_models import SkillCard
    from registry.services.agent_service import agent_service
    from registry.services.federation.agentcore_client import (
        AgentCoreFederationClient,
    )
    from registry.services.federation_reconciliation import (
        reconcile_agentcore_records,
    )
    from registry.services.skill_service import get_skill_service

    logger.info("Syncing from AWS Agent Registry...")

    agentcore_client = AgentCoreFederationClient(
        aws_region=federation_config.aws_registry.aws_region
    )
    records = agentcore_client.fetch_all_records(
        registry_configs=federation_config.aws_registry.registries,
        sync_timeout_seconds=federation_config.aws_registry.sync_timeout_seconds,
        max_concurrent_fetches=federation_config.aws_registry.max_concurrent_fetches,
    )

    synced_paths: dict[str, set[str]] = {
        "servers": set(),
        "agents": set(),
        "skills": set(),
    }

    # Register servers (MCP records)
    server_count = 0
    for server_data in records["servers"]:
        try:
            # Peer content: strip proxy fields (no proxying federated entities).
            server_data = strip_proxy_fields(server_data)
            server_path = server_data.get("path")
            if not server_path:
                continue

            if "id" not in server_data or not server_data["id"]:
                server_data["id"] = str(uuid4())

            success = await server_service.register_server(server_data)
            if not success:
                if "id" not in server_data or not server_data["id"]:
                    server_data["id"] = str(uuid4())
                success = await server_service.update_server(server_path, server_data)

            if success:
                await server_service.toggle_service(server_path, True)
                server_count += 1
                synced_paths["servers"].add(server_path)
        except Exception as e:
            logger.error(
                f"Failed to sync AgentCore server {server_data.get('server_name', 'unknown')}: {e}"
            )

    # Register agents (A2A + CUSTOM records)
    agent_count = 0
    for agent_data in records["agents"]:
        try:
            agent_data = strip_proxy_fields(agent_data)  # peer content: no proxying
            agent_path = agent_data.get("path")
            if not agent_path:
                continue

            try:
                agent_card = AgentCard(**agent_data)
                await agent_service.register_agent(agent_card)
                agent_count += 1
                synced_paths["agents"].add(agent_path)
            except ValueError:
                # Path already exists -- update instead
                await agent_service.update_agent(agent_path, agent_data)
                agent_count += 1
                synced_paths["agents"].add(agent_path)
        except Exception as e:
            logger.error(f"Failed to sync AgentCore agent {agent_data.get('name', 'unknown')}: {e}")

    # Register skills (AGENT_SKILLS records)
    skill_count = 0
    skill_service = get_skill_service()
    skill_repo = get_skill_repository()
    for skill_data in records["skills"]:
        try:
            skill_data = strip_proxy_fields(skill_data)  # peer content: no proxying
            skill_path = skill_data.get("path")
            if not skill_path:
                continue

            try:
                skill_card = SkillCard(**skill_data)
                await skill_repo.create(skill_card)
                skill_count += 1
                synced_paths["skills"].add(skill_path)
            except Exception as create_err:
                # Skill already exists -- update instead
                logger.debug(f"Skill create failed for {skill_path}, trying update: {create_err}")
                update_fields = {
                    k: v for k, v in skill_data.items() if k not in ("path", "id", "created_at")
                }
                await skill_repo.update(skill_path, update_fields)
                skill_count += 1
                synced_paths["skills"].add(skill_path)
        except Exception as e:
            logger.error(f"Failed to sync AgentCore skill {skill_data.get('name', 'unknown')}: {e}")

    logger.info(
        f"Synced from AWS Agent Registry: "
        f"{server_count} servers, {agent_count} agents, {skill_count} skills"
    )

    # Run reconciliation to remove stale records
    logger.info("Running AgentCore reconciliation after startup sync...")
    try:
        server_repo = get_server_repository()
        agent_repo = get_agent_repository()

        reconciliation_result = await reconcile_agentcore_records(
            config=federation_config,
            server_service=server_service,
            server_repo=server_repo,
            agent_repo=agent_repo,
            skill_repo=skill_repo,
            synced_paths=synced_paths,
        )

        logger.info(
            f"AgentCore reconciliation complete: "
            f"removed {reconciliation_result.get('total_removed', 0)} stale records"
        )
    except Exception as e:
        logger.error(
            f"AgentCore reconciliation failed (continuing with startup): {e}",
            exc_info=True,
        )


async def _apply_aws_registry_env_vars() -> None:
    """Apply AWS_REGISTRY_FEDERATION_ENABLED env var to the federation config.

    When the env var is set (e.g. via ECS task definition or .env),
    it overrides the aws_registry.enabled flag in the MongoDB federation
    config document. Creates the config document if it does not exist.

    Other aws_registry settings (region, sync_on_startup, registries)
    are managed exclusively via the /api/federation/config API.
    """
    from registry.repositories.factory import get_federation_config_repository
    from registry.schemas.federation_schema import FederationConfig

    env_enabled = os.environ.get("AWS_REGISTRY_FEDERATION_ENABLED", "").lower()

    if not env_enabled:
        logger.debug("AWS_REGISTRY_FEDERATION_ENABLED not set, skipping env var override")
        return

    enabled = env_enabled in ("true", "1", "yes")
    logger.info(f"AWS_REGISTRY_FEDERATION_ENABLED={enabled} (from env var)")

    federation_repo = get_federation_config_repository()
    config = await federation_repo.get_config("default")

    if config is None:
        config = FederationConfig()

    config.aws_registry.enabled = enabled

    await federation_repo.save_config(config, "default")
    logger.info(f"Federation config updated: aws_registry.enabled={enabled}")


def _is_aws_federation_enabled(
    federation_config: Any,
) -> bool:
    """Report whether AgentCore registry federation is on.

    Args:
        federation_config: The loaded ``FederationConfig``, or ``None`` when the
            config could not be read.

    Returns:
        ``True`` only when the config loaded and the flag is set. An unreadable
        config counts as enabled, so the credential warning stays quiet rather
        than telling an operator to detach a profile a federation they cannot
        confirm may need.
    """
    if federation_config is None:
        return True

    aws_registry = getattr(federation_config, "aws_registry", None)
    if aws_registry is None:
        return True

    return bool(getattr(aws_registry, "enabled", True))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle management."""
    # Record server start time for uptime tracking
    server_start_time = datetime.now(UTC)
    set_server_start_time(server_start_time)
    logger.info(f"Server started at: {server_start_time.isoformat()}")

    logger.info("🚀 Starting MCP Gateway Registry...")

    # Validate and potentially correct mode combination
    original_deployment = settings.deployment_mode
    original_registry = settings.registry_mode

    corrected_deployment, corrected_registry, was_corrected = _validate_mode_combination(
        original_deployment, original_registry
    )

    if was_corrected:
        _print_config_warning_banner(
            original_deployment, original_registry, corrected_deployment, corrected_registry
        )
        # Update settings (use object.__setattr__ for frozen pydantic settings)
        object.__setattr__(settings, "deployment_mode", corrected_deployment)
        object.__setattr__(settings, "registry_mode", corrected_registry)

    # Apply internal-deployment classification default/correction (issue #1216)
    _resolve_internal_deployment_classification()

    # Loudly warn if A2A reverse-proxy is enabled but the (now-finalized)
    # deployment mode force-disables it (registry-only). Called after mode
    # correction so it reflects the effective deployment_mode.
    print_a2a_reverse_proxy_mode_banner(settings)
    print_embeddings_extra_headers_inert_banner(settings)
    print_keycloak_registration_upgrade_banner(settings)
    print_llm_analyzer_unavailable_banner(
        {
            "SECURITY_ANALYZERS": settings.security_analyzers,
            "AGENT_SECURITY_ANALYZERS": settings.agent_security_analyzers,
            "SKILL_SECURITY_ANALYZERS": settings.skill_security_analyzers,
        }
    )

    # Log startup configuration
    _log_startup_configuration()

    # Log warnings for ineffective SHOW_*_TAB overrides
    log_tab_visibility_warnings(settings)

    # Resolve forward-proxy egress configuration now (issue #1832), so a bad
    # EGRESS_FORWARD_PROXY_CA_BUNDLE path fails the process here rather than
    # surfacing as a certificate error on the first proxied request, hours later.
    # Also emits the one INFO line that makes "is the proxy flag actually on in
    # this pod" answerable from the logs alone.
    from registry.utils.url_guard import validate_forward_proxy_config

    validate_forward_proxy_config()

    # Initialize Prometheus metrics
    _initialize_deployment_metrics()

    # Log OTel SDK + metrics emission state (issue #1122)
    _log_otel_state()

    # Validate required configuration settings
    logger.info("🔍 Validating configuration...")
    errors = []

    if not settings.registry_url:
        errors.append("REGISTRY_URL is required")

    if not settings.registry_name:
        errors.append("REGISTRY_NAME is required")

    if not settings.registry_organization_name:
        errors.append("REGISTRY_ORGANIZATION_NAME is required")

    if errors:
        logger.error(
            "Configuration validation failed",
            extra={"errors": errors},
        )
        raise RuntimeError(f"Configuration errors: {', '.join(errors)}")

    logger.info(
        "Configuration validated successfully",
        extra={
            "registry_name": settings.registry_name,
            "registry_url": settings.registry_url,
            "organization": settings.registry_organization_name,
        },
    )

    # Initialize audit logger reference (middleware added at module level)
    audit_logger = getattr(app.state, "audit_logger", None)
    if audit_logger:
        logger.info(f"✅ Audit logging enabled. Writing to: {settings.audit_log_path}")

    try:
        # Load scopes configuration from repository
        logger.info("🔐 Loading scopes configuration from repository...")
        from registry.auth.dependencies import reload_scopes_from_repository

        await reload_scopes_from_repository()

        # Issue #1026: audit scope rows that predate tool-level enforcement.
        # Rows missing a `tools` key now fail closed for list/call; warn
        # operators so they can migrate to tools: ["all"] if wildcard was
        # intended before restricted users notice the change.
        try:
            from registry.auth.access_resolver import audit_legacy_scopes_on_startup

            await audit_legacy_scopes_on_startup()
        except Exception as audit_exc:
            logger.warning(
                "Legacy scope audit failed (non-fatal, continuing startup): %s",
                audit_exc,
            )

        # Seed the reserved quarantine groups (idempotent; visible in API/UI even
        # when empty and regardless of RATE_LIMITING_ENABLED). Non-fatal on error.
        try:
            from registry.rate_limiting.definitions_repository import DefinitionsRepository

            await DefinitionsRepository().seed_reserved_groups()
        except Exception as seed_exc:
            logger.warning(
                "Reserved quarantine group seeding failed (non-fatal, continuing startup): %s",
                seed_exc,
            )

        # Initialize services in order
        logger.info("📚 Loading server definitions and state...")
        await server_service.load_servers_and_state()

        # Initialize DocumentDB search (embeddings are persisted and survive restarts)
        search_repo = get_search_repository()

        logger.info("� Initializing DocumentDB search service...")
        await search_repo.initialize()
        logger.info("✅ DocumentDB search index is persistent, skipping startup re-index")

        # Load agent state (in-memory service cache)
        logger.info("📋 Loading agent cards and state...")
        await agent_service.load_agents_and_state()

        logger.info("🏥 Initializing health monitoring service...")
        await health_service.initialize()

        logger.info("🔗 Checking federation configuration...")
        from registry.repositories.factory import get_federation_config_repository

        # Apply env var overrides (e.g. from ECS/terraform) before loading config
        try:
            await _apply_aws_registry_env_vars()
        except Exception as e:
            logger.error(
                f"Failed to apply AWS Registry env vars (continuing with startup): {e}",
                exc_info=True,
            )

        # Bound before the try so the AWS credential check below can read it even
        # if loading the config raises.
        federation_config = None

        try:
            # Load federation config
            federation_repo = get_federation_config_repository()
            federation_config = await federation_repo.get_config("default")

            if federation_config and federation_config.is_any_federation_enabled():
                logger.info(
                    f"Federation enabled for: {', '.join(federation_config.get_enabled_federations())}"
                )

                # Sync on startup if configured
                sync_on_startup = (
                    (
                        federation_config.anthropic.enabled
                        and federation_config.anthropic.sync_on_startup
                    )
                    or (federation_config.asor.enabled and federation_config.asor.sync_on_startup)
                    or (
                        federation_config.aws_registry.enabled
                        and federation_config.aws_registry.sync_on_startup
                    )
                )

                if sync_on_startup:
                    logger.info("🔄 Syncing servers from federated registries on startup...")
                    # Issue #1129: bound the entire startup-sync block so a slow or
                    # unreachable upstream registry can't block FastAPI lifespan. The
                    # full background-task refactor is tracked in #1129; this is the
                    # minimal cap to prevent crash-loops when sync would otherwise
                    # blow past the entrypoint's nginx-config wait.
                    sync_deadline_seconds = int(
                        os.environ.get("FEDERATION_STARTUP_SYNC_TIMEOUT_SECONDS", "60")
                    )
                    sync_started_at = time.monotonic()
                    try:
                        from registry.services.federation.anthropic_client import (
                            AnthropicFederationClient,
                        )

                        # Sync Anthropic servers if enabled and sync_on_startup is true
                        if (
                            federation_config.anthropic.enabled
                            and federation_config.anthropic.sync_on_startup
                        ):
                            logger.info("Syncing from Anthropic MCP Registry...")
                            # Per-request timeout of 5s (down from default 30s) so
                            # a single slow server can't consume the whole 60s budget.
                            anthropic_client = AnthropicFederationClient(
                                endpoint=federation_config.anthropic.endpoint,
                                timeout_seconds=5,
                            )
                            # fetch_all_servers is synchronous (httpx.Client); run it
                            # in a thread with a remaining-budget timeout so the event
                            # loop stays free and we can actually cancel.
                            remaining = max(
                                1.0, sync_deadline_seconds - (time.monotonic() - sync_started_at)
                            )
                            servers = await asyncio.wait_for(
                                asyncio.to_thread(
                                    anthropic_client.fetch_all_servers,
                                    federation_config.anthropic.servers,
                                ),
                                timeout=remaining,
                            )

                            # Register servers
                            from registry.schemas.proxy_mixin import strip_proxy_fields

                            synced_count = 0
                            for server_data in servers:
                                try:
                                    # Peer content: strip proxy fields (no proxying federated entities).
                                    server_data = strip_proxy_fields(server_data)
                                    server_path = server_data.get("path")
                                    if not server_path:
                                        continue

                                    # Ensure UUID id field exists for federation sync
                                    if "id" not in server_data or not server_data["id"]:
                                        server_data["id"] = str(uuid4())

                                    # Register or update server
                                    success: (
                                        dict[str, Any] | bool
                                    ) = await server_service.register_server(server_data)
                                    if not success:
                                        # Ensure UUID exists before updating (for servers registered before UUID feature)
                                        if "id" not in server_data or not server_data["id"]:
                                            server_data["id"] = str(uuid4())
                                        success = await server_service.update_server(
                                            server_path, server_data
                                        )

                                    if success:
                                        # Enable the server
                                        await server_service.toggle_service(server_path, True)
                                        synced_count += 1
                                        logger.info(
                                            f"Synced: {server_data.get('server_name', server_path)}"
                                        )
                                except Exception as e:
                                    logger.error(
                                        f"Failed to sync server {server_data.get('server_name', 'unknown')}: {e}"
                                    )

                            logger.info(f"✅ Synced {synced_count} servers from Anthropic")

                            # Run reconciliation after sync to remove stale servers
                            logger.info("🔄 Running reconciliation after startup sync...")
                            try:
                                from registry.repositories.factory import (
                                    get_server_repository,
                                )
                                from registry.services.federation_reconciliation import (
                                    reconcile_anthropic_servers,
                                )

                                server_repo = get_server_repository()
                                reconciliation_result = await reconcile_anthropic_servers(
                                    config=federation_config,
                                    server_service=server_service,
                                    server_repo=server_repo,
                                    nginx_service=None,
                                    skip_nginx_regen=True,
                                )

                                logger.info(
                                    f"✅ Reconciliation complete: "
                                    f"removed {reconciliation_result['removed_count']} stale servers, "
                                    f"expected {reconciliation_result['expected_count']}, "
                                    f"found {reconciliation_result['actual_count']} in DB"
                                )
                            except Exception as e:
                                logger.error(
                                    f"⚠️ Reconciliation failed (continuing with startup): {e}",
                                    exc_info=True,
                                )

                        # ASOR sync would go here if needed

                        # AgentCore sync (AWS Agent Registry)
                        if (
                            federation_config.aws_registry.enabled
                            and federation_config.aws_registry.sync_on_startup
                        ):
                            try:
                                await _sync_agentcore_on_startup(
                                    federation_config=federation_config,
                                    server_service=server_service,
                                )
                            except Exception as e:
                                logger.error(
                                    f"AgentCore federation sync failed (continuing with startup): {e}",
                                    exc_info=True,
                                )

                    except TimeoutError:
                        logger.warning(
                            "⚠️ Federation startup sync exceeded %ds budget — abandoning to "
                            "let the registry come up. Set FEDERATION_STARTUP_SYNC_TIMEOUT_SECONDS "
                            "to extend, or trigger sync manually after startup. See issue #1129.",
                            sync_deadline_seconds,
                        )
                    except Exception as e:
                        logger.error(
                            f"⚠️ Federation sync failed (continuing with startup): {e}",
                            exc_info=True,
                        )
            else:
                logger.info("Federation is disabled or not configured")
        except Exception as e:
            logger.error(f"Failed to load federation config: {e}")
            logger.info("Continuing without federation")

        # Issue #1861: say which AWS identity this process runs as, and warn when
        # it can reach instance-metadata credentials no enabled feature needs.
        # Runs after the federation config load so the AgentCore flag is known.
        await log_aws_credential_posture(
            aws_federation_enabled=_is_aws_federation_enabled(federation_config),
        )

        logger.info("Initializing peer federation service...")
        peer_federation_service = get_peer_federation_service()
        await peer_federation_service.load_peers_and_state()
        logger.info(f"Loaded {len(peer_federation_service.registered_peers)} peer registries")

        # Start peer sync scheduler for scheduled federation sync
        logger.info("Starting peer sync scheduler...")
        peer_sync_scheduler = get_peer_sync_scheduler()
        await peer_sync_scheduler.start()
        logger.info("Peer sync scheduler started")

        # Start ARD ai-catalog ingestion scheduler (issue #1296). Runs only when
        # the ai_catalog federation config is enabled; safe no-op otherwise.
        from registry.services.ard_ingestion_scheduler import get_ard_ingestion_scheduler
        from registry.services.ard_ingestion_service import get_ard_ingestion_service

        ard_ingestion_scheduler = get_ard_ingestion_scheduler()
        await ard_ingestion_scheduler.start()
        try:
            ard_cfg = await get_ard_ingestion_service().get_config()
            if ard_cfg.enabled and ard_cfg.sync_on_startup and ard_cfg.sources:
                logger.info(
                    "Running ARD ingestion startup pass for %d source(s)", len(ard_cfg.sources)
                )
                await get_ard_ingestion_service().ingest_all()
        except Exception as e:  # noqa: BLE001
            logger.error("ARD ingestion startup pass failed: %s", e, exc_info=True)

        # Start ANS sync scheduler
        if settings.ans_integration_enabled:
            from registry.services.ans_sync_scheduler import get_ans_sync_scheduler

            ans_scheduler = get_ans_sync_scheduler()
            await ans_scheduler.start()
            logger.info("ANS sync scheduler started")

        # Start agent batch worker (issue #956)
        from registry.services.agent_batch_worker import get_agent_batch_worker

        agent_batch_worker = get_agent_batch_worker()
        await agent_batch_worker.start()

        # Ensure unique index on idp_m2m_clients.client_id for the direct
        # M2M registration API (issue #851). Only when feature is enabled.
        if settings.m2m_direct_registration_enabled:
            try:
                from registry.repositories.documentdb.client import get_documentdb_client
                from registry.services.m2m_management_service import (
                    M2MManagementService,
                )

                m2m_db = await get_documentdb_client()
                await M2MManagementService(m2m_db).ensure_indexes()
            except Exception as e:
                logger.warning(
                    f"Failed to ensure idp_m2m_clients index (continuing with startup): {e}",
                )

        # Initialize built-in demo servers (airegistry-tools)
        # Skipped when DISABLE_AI_REGISTRY_TOOLS_SERVER=true (e.g. GitOps/production deployments)
        if not settings.disable_ai_registry_tools_server:
            logger.info("Initializing demo servers...")
            from registry.services.demo_servers_init import initialize_demo_servers

            await initialize_demo_servers()
        else:
            logger.info(
                "Demo server auto-registration disabled (DISABLE_AI_REGISTRY_TOOLS_SERVER=true)"
            )

        # Verify registration gate connectivity (non-blocking)
        from registry.services.registration_gate_service import verify_gate_connectivity

        try:
            await verify_gate_connectivity()
        except Exception as e:
            logger.warning(
                f"Registration gate connectivity check failed (continuing with startup): {e}"
            )

        # Clean up any stale nginx config temp files left behind by a
        # SIGKILL-interrupted previous run (issue #1044). Best-effort: this
        # is a no-op on fresh container filesystems.
        from registry.core.nginx_service import _cleanup_stale_temp_files

        _cleanup_stale_temp_files(settings.nginx_config_path)

        # Always generate nginx configuration at startup to ensure placeholders are replaced
        # In registry-only mode, generate base config without MCP server location blocks
        if settings.nginx_updates_enabled:
            logger.info("Generating initial Nginx configuration with MCP server locations...")
            enabled_service_paths = await server_service.get_enabled_services()
            enabled_servers = {}
            for path in enabled_service_paths:
                server_info = await server_service.get_server_info(path)
                if server_info:
                    enabled_servers[path] = server_info
            async with nginx_service.reload_lock:
                await nginx_service.generate_config_async(enabled_servers)
        else:
            logger.info("Generating base Nginx configuration (registry-only mode)...")
            # Generate base config with empty location blocks but substitute all placeholders
            async with nginx_service.reload_lock:
                await nginx_service.generate_config_async({}, force_base_config=True)

        # Start the debounced nginx reload scheduler (issue #1087).
        # Seed the hash from the config just written so the first tick doesn't
        # trigger a redundant reload.
        from registry.core.nginx_service import nginx_reload_scheduler

        try:
            startup_config = settings.nginx_config_path.read_text()
            nginx_reload_scheduler.seed_hash(startup_config)
        except Exception:  # nosec B110 - best-effort seed of nginx reload hash at startup
            pass

        await nginx_reload_scheduler.start()

        # OpenAPI MCP servers (issue #2022): keep the container in step.
        from registry.services import openapi_mcp_reconciler

        if settings.openapi_mcp_enabled:
            await openapi_mcp_reconciler.start()
        else:
            await openapi_mcp_reconciler.warn_if_disabled_with_records()

        # Records created before owner account ids were recorded: log the
        # match mode and how many remain, then keep the gauge current. A
        # failed count is logged and never stops startup.
        from registry.services.ownership_service import (
            log_records_without_owner_id,
            start_owner_count_refresher,
        )

        await log_records_without_owner_id()
        await start_owner_count_refresher()

        logger.info("All services initialized successfully!")

        # Initialize and send anonymous startup telemetry (opt-out: MCP_TELEMETRY_DISABLED=1)
        await initialize_telemetry()
        await send_startup_ping()
        await start_heartbeat_scheduler()

        # Start the GitHub-release update-check poller (admin banner; air-gap safe)
        from registry.core.update_check import start_update_checker

        await start_update_checker()

    except Exception as e:
        logger.error(f"❌ Failed to initialize services: {e}", exc_info=True)
        raise

    # Application is ready
    yield

    # Shutdown tasks
    logger.info("🔄 Shutting down MCP Gateway Registry...")
    try:
        # Stop agent batch worker (issue #956)
        from registry.services.agent_batch_worker import get_agent_batch_worker

        await get_agent_batch_worker().stop()

        # Stop ANS sync scheduler
        if settings.ans_integration_enabled:
            from registry.services.ans_sync_scheduler import get_ans_sync_scheduler

            ans_scheduler = get_ans_sync_scheduler()
            await ans_scheduler.stop()

        # Stop telemetry scheduler
        await stop_heartbeat_scheduler()

        # Stop peer sync scheduler
        peer_sync_scheduler = get_peer_sync_scheduler()
        await peer_sync_scheduler.stop()

        # Stop ARD ingestion scheduler
        from registry.services.ard_ingestion_scheduler import get_ard_ingestion_scheduler

        await get_ard_ingestion_scheduler().stop()

        # Stop update-check poller
        from registry.core.update_check import stop_update_checker

        await stop_update_checker()

        # Shutdown audit logger if enabled
        if audit_logger is not None:
            logger.info("📝 Closing audit logger...")
            await audit_logger.close()

        # Stop the debounced nginx reload scheduler
        from registry.core.nginx_service import nginx_reload_scheduler

        await nginx_reload_scheduler.stop()

        from registry.services import openapi_mcp_reconciler

        await openapi_mcp_reconciler.stop()

        from registry.services.ownership_service import stop_owner_count_refresher

        await stop_owner_count_refresher()

        # Shutdown services gracefully
        await health_service.shutdown()

        # Close pooled egress HTTP clients AFTER the health loop is drained, so no
        # health/telemetry/peer/update egress call runs on an already-closed client.
        from registry.utils.url_guard import aclose_shared_clients

        await aclose_shared_clients()
        logger.info("Shutdown completed successfully!")
    except Exception as e:
        logger.error(f"❌ Error during shutdown: {e}", exc_info=True)


# Create FastAPI application
app = FastAPI(
    title="MCP Gateway Registry",
    description="A registry and management system for Model Context Protocol (MCP) servers",
    version=__version__,
    lifespan=lifespan,
    root_path=os.environ.get("ROOT_PATH", ""),  # Support path-based routing with ALB
    swagger_ui_parameters={
        "persistAuthorization": True,
    },
    openapi_tags=[
        {
            "name": "Authentication",
            "description": "OAuth2 and session-based authentication endpoints",
        },
        {
            "name": "Server Management",
            "description": "MCP server registration and management. Requires JWT Bearer token authentication.",
        },
        {
            "name": "Agent Management",
            "description": "A2A agent registration and management. Requires JWT Bearer token authentication.",
        },
        {
            "name": "Management API",
            "description": "IAM and user management operations. Requires JWT Bearer token with admin permissions.",
        },
        {
            "name": "Semantic Search",
            "description": "Vector-based semantic search for agents. Requires JWT Bearer token authentication.",
        },
        {"name": "Health Monitoring", "description": "Service health check endpoints"},
        {
            "name": "Anthropic Registry API",
            "description": "Anthropic-compatible registry API (v0.1) for MCP server discovery",
        },
        {
            "name": "federation",
            "description": "Federation configuration and peer-to-peer registry synchronization APIs",
        },
        {
            "name": "peer-management",
            "description": "Peer registry management API for configuring and synchronizing with peer registries. Requires JWT Bearer token authentication.",
        },
        {
            "name": "Audit Logs",
            "description": "Audit log viewing and export endpoints. Requires admin permissions.",
        },
        {
            "name": "Application Logs",
            "description": "Centralized application log retrieval API. Requires admin permissions.",
        },
        {
            "name": "skills",
            "description": "Agent Skills registration and management. Requires JWT Bearer token authentication.",
        },
        {
            "name": "virtual-servers",
            "description": "Virtual MCP Server management. Aggregate tools from multiple backends into unified endpoints.",
        },
    ],
)

# Issue #1122: programmatic FastAPI auto-instrumentation. Emits HTTP
# semantic-convention metrics (http.server.duration histogram + counter,
# http.server.active_requests gauge) and spans for every route, with
# attributes including http.route (template form, NOT the raw URL),
# http.method, http.status_code. Works whether or not opentelemetry-
# instrument is wrapping uvicorn at startup. Skipped when the wrapper has
# already instrumented the app, to avoid the "already instrumented" warning
# and any double-instrumentation side effects observed on ECS.
try:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    if getattr(app, "_is_instrumented_by_opentelemetry", False):
        logger.info(
            "FastAPI already instrumented by opentelemetry-instrument; skipping programmatic instrument_app"
        )
    else:
        FastAPIInstrumentor.instrument_app(app)
        logger.info("Programmatic FastAPI auto-instrumentation enabled (issue #1122)")
except ImportError:
    logger.debug("opentelemetry-instrumentation-fastapi not installed; HTTP auto-metrics disabled")
except Exception as exc:
    logger.warning("FastAPI auto-instrumentation failed: %s", exc)

# Add WWW-Authenticate middleware for MCP-facing 401s (RFC 9728 §5.1).
# Must be added BEFORE CORS so the response-mutation step runs LAST in
# Starlette's LIFO middleware order (i.e. after CORS adds its own headers),
# preserving the WWW-Authenticate header for the client.
try:
    from registry.auth.oauth_metadata import (
        build_canonical_resource_url,
        build_resource_metadata_url,
        enforce_https,
    )

    _canonical_resource_url = build_canonical_resource_url(settings.registry_url)
    enforce_https(_canonical_resource_url, https_required=settings.mcp_https_required)
    _resource_metadata_url = build_resource_metadata_url(_canonical_resource_url)
    app.add_middleware(
        WWWAuthenticateMiddleware,
        resource_metadata_url=_resource_metadata_url,
    )
    logger.info(
        f"Registered WWW-Authenticate middleware for MCP 401s "
        f"(resource_metadata={_resource_metadata_url})"
    )
except ValueError as exc:
    logger.error(
        f"Failed to register WWW-Authenticate middleware: {exc}. "
        "MCP discovery clients will not receive WWW-Authenticate headers on 401s."
    )

# Add CORS middleware with an explicit, fail-closed origin allowlist.
#
# Because credentials (cookies / Authorization) are sent cross-origin, the set
# of trusted origins MUST be exact and operator-controlled — never a wildcard
# or a broad regex. settings.cors_allowed_origins_list resolves to the union of
# CORS_ALLOWED_ORIGINS, the registry's own origin, and (only in local dev) the
# loopback dev-server origins. If nothing resolves, the list is empty and only
# same-origin requests are accepted.
_cors_allowed_origins = settings.cors_allowed_origins_list
if _cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    logger.info(f"CORS enabled for {len(_cors_allowed_origins)} allowed origin(s)")
else:
    # Fail closed: no trusted origins resolved, so do not register a
    # credentialed CORS policy at all. Cross-origin browser requests are
    # rejected; same-origin traffic is unaffected.
    logger.warning(
        "No CORS origins configured (CORS_ALLOWED_ORIGINS empty and registry_url "
        "did not resolve to a usable origin); cross-origin requests will be denied. "
        "Set CORS_ALLOWED_ORIGINS to the exact browser origins that need access."
    )

# Add registry mode middleware to filter endpoints based on REGISTRY_MODE
# This must be after CORS (to allow preflight) and before audit (to log blocked requests)
if settings.registry_mode != RegistryMode.FULL:
    logger.info(f"Adding registry mode middleware - mode: {settings.registry_mode.value}")
    app.add_middleware(RegistryModeMiddleware)

# Issue #1122: register the OTel-emitting metrics middleware. Emits
# registry_operation_total / _duration_ms, tool_discovery_total / _duration_ms,
# and (when METRICS_LEGACY_HTTP_POST=true) the legacy HTTP POST to
# metrics-service. The middleware was previously defined but never
# registered with the app, so these counters never reached any exporter.
app.add_middleware(RegistryMetricsMiddleware, service_name="registry")
logger.info("Registered RegistryMetricsMiddleware (issue #1122)")

# Add audit middleware if enabled (must be added before app starts)
if settings.audit_log_enabled:
    logger.info("📝 Initializing audit logging...")

    # Get audit repository if MongoDB audit logging is enabled
    _audit_repository = None
    _mongodb_enabled = settings.audit_log_mongodb_enabled
    if _mongodb_enabled:
        from registry.repositories.factory import get_audit_repository

        _audit_repository = get_audit_repository()
        if _audit_repository:
            logger.info("📊 MongoDB audit storage enabled")
        else:
            logger.warning("⚠️ MongoDB audit storage requested but repository unavailable")
            _mongodb_enabled = False

    # Durability guard (fail closed). Without a durable sink, audit records
    # degrade to best-effort JSON log lines that can be lost on restart, are not
    # queryable for forensics, and are trivially rotated away — i.e. not a
    # dependable audit trail for a repudiation-sensitive deployment. When
    # AUDIT_LOG_REQUIRE_DURABLE is set (the default), refuse to start rather than
    # run with a non-durable audit trail. Operators who accept a non-durable
    # trail (local/dev) must explicitly opt out via AUDIT_LOG_REQUIRE_DURABLE=false.
    enforce_durable_audit_sink(
        durable_sink_available=_mongodb_enabled,
        require_durable=settings.audit_log_require_durable,
    )

    _audit_logger = AuditLogger(
        log_dir=str(settings.audit_log_path),
        rotation_hours=settings.audit_log_rotation_hours,
        rotation_max_mb=settings.audit_log_rotation_max_mb,
        local_retention_hours=settings.audit_log_local_retention_hours,
        stream_name="registry-api-access",
        mongodb_enabled=_mongodb_enabled,
        audit_repository=_audit_repository,
    )
    # Store audit logger in app state for lifespan access
    app.state.audit_logger = _audit_logger

    # Add audit middleware to the app
    add_audit_middleware(
        app,
        audit_logger=_audit_logger,
        log_health_checks=settings.audit_log_health_checks,
        log_static_assets=settings.audit_log_static_assets,
    )

# Added last, so it is the outermost of the registry's own middleware and runs
# before the audit middleware and every other registry component that could
# read cookies. OpenTelemetry's ASGI middleware, added by instrument_app above
# or by the opentelemetry-instrument wrapper, wraps the whole stack and runs
# before it, so OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_SERVER_REQUEST must
# never list Cookie: OTel would record the raw session cookie. This middleware
# reads the session cookie once through the shared reader, caches the result in
# the scope, and removes the session cookie from the Cookie header fields passed
# on, so a handler that reads it any other way than request_session_cookie gets
# nothing. When it refused a duplicated session cookie, it also adds the expiry
# of both session cookie variants to whatever response the request gets.
app.add_middleware(SessionCookieIsolationMiddleware)

# Register API routers with /api prefix
app.include_router(system_router, tags=["System"])  # /api/version, /api/stats
app.include_router(auth_router, prefix="/api/auth", tags=["Authentication"])
# Egress credential vault routes MUST be registered before servers_router: the
# servers_router has a greedy GET/PUT/PATCH "/servers/{path:path}" that would
# otherwise shadow "/servers/{server_path}/egress-auth" (matching the egress
# suffix as part of the server path and 404ing). First match wins in Starlette.
app.include_router(egress_auth_router, prefix="/api")
app.include_router(servers_router, prefix="/api", tags=["Server Management"])
app.include_router(ans_router, prefix="/api", tags=["ANS Integration"])
app.include_router(agent_router, prefix="/api", tags=["Agent Management"])
app.include_router(management_router, prefix="/api")
app.include_router(search_router, prefix="/api/search", tags=["Semantic Search"])
app.include_router(federation_router, prefix="/api", tags=["federation"])
app.include_router(skill_router, prefix="/api", tags=["skills"])
app.include_router(config_router, prefix="/api/config", tags=["config"])
app.include_router(virtual_server_router, prefix="/api", tags=["virtual-servers"])
app.include_router(tool_access_router, prefix="/api", tags=["tool-access"])
if apply_openapi_mcp_mode_gate(settings):
    app.include_router(openapi_server_router, prefix="/api", tags=["openapi-servers"])
    logger.info("OpenAPI MCP servers enabled; registered /api/openapi-servers routes")
if settings.custom_entity_types_enabled:
    app.include_router(custom_type_router, prefix="/api", tags=["custom-types"])
    app.include_router(custom_entity_router, prefix="/api", tags=["custom-entities"])
    logger.info("Custom entity types feature enabled; registered custom-type/custom routes")
app.include_router(internal_router, prefix="/api")
# Note: egress_auth_router is registered earlier (before servers_router) so its
# /servers/{server_path}/egress-auth routes are not shadowed by the greedy
# servers "/servers/{path:path}" route.
if settings.egress_auth_enabled:
    app.include_router(egress_oauth_facade_router, tags=["Egress OAuth Facade"])
    logger.info("Egress OAuth AS facade enabled; registered /oauth2/egress/* routes")
app.include_router(health_router, prefix="/api/health", tags=["Health Monitoring"])
app.include_router(federation_export_router)
app.include_router(peer_management_router)
app.include_router(audit_router, prefix="/api", tags=["Audit Logs"])
app.include_router(log_router, prefix="/api", tags=["Application Logs"])
app.include_router(export_router, tags=["Data Export"])
app.include_router(registry_management_router, prefix="/api")
app.include_router(embeddings_admin_router, prefix="/api")
app.include_router(ownership_admin_router, prefix="/api")

# Register IdP M2M management routers (Okta and Auth0)
app.include_router(okta_m2m_router, prefix="/api", tags=["Okta M2M"])
app.include_router(auth0_m2m_router, prefix="/api", tags=["Auth0 M2M"])

# Direct M2M client registration API (issue #851)
# Does not require IdP Admin API token. Gated by feature flag.
if settings.m2m_direct_registration_enabled:
    app.include_router(m2m_management_router, prefix="/api", tags=["M2M Management"])

app.include_router(rate_limit_router, prefix="/api", tags=["Rate Limiting"])

# Direct user-to-group fallback registration API (issue #1127). The router
# already declares its full /api/iam/user-groups prefix and tag, so include
# it without an additional prefix override.
app.include_router(iam_user_groups_router)

# Proxied-entity listing for the IAM scope editor (gateway-proxy feature). Router
# declares its own /api/iam/proxied-entities prefix.
from registry.api.proxied_entities_routes import router as proxied_entities_router

app.include_router(proxied_entities_router)

# Register Anthropic MCP Registry API (public API for MCP servers only)
app.include_router(registry_router, prefix="/api/registry", tags=["Registry Card"])

# Register well-known discovery router
app.include_router(wellknown_router, prefix="/.well-known", tags=["Discovery"])

# CIMD (Client ID Metadata Document) publisher at /oauth/client-metadata.json.
# Root-mounted (NOT under /.well-known): a CIMD is a client-published resource,
# and the document URL is the registry's OAuth client_id.
app.include_router(cimd_router, tags=["Discovery"])

# Register ARD Registry adapter (POST /api/ard/search, GET /api/ard/agents, issue #1295)
from fastapi.exceptions import RequestValidationError  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from registry.api.ard_routes import (  # noqa: E402
    ard_http_exception_handler,
    ard_validation_exception_handler,
)
from registry.api.ard_routes import router as ard_router  # noqa: E402

app.include_router(ard_router, prefix="/api/ard", tags=["ARD Registry"])
# ARD error envelope: reshape HTTPException / validation errors on /api/ard/* only;
# default behavior is preserved for every other path.
app.add_exception_handler(StarletteHTTPException, ard_http_exception_handler)  # type: ignore[arg-type]  # FastAPI narrows exc type; Starlette signature expects base Exception
app.add_exception_handler(RequestValidationError, ard_validation_exception_handler)  # type: ignore[arg-type]  # FastAPI narrows exc type; Starlette signature expects base Exception


# SSRF / URL validation: any registration or fetch path that persists or
# reaches a user/registry-controlled URL raises UrlValidationError when the
# target is unsafe (bad scheme, private/metadata IP, or nginx metacharacters).
# Surface it as a clean 400 rather than a 500 so the caller learns the URL was
# rejected. Fails closed by construction: the request is denied before any
# outbound connection or persistence.
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.requests import Request as _StarletteRequest  # noqa: E402

from registry.exceptions import UrlValidationError  # noqa: E402


async def _url_validation_exception_handler(
    request: _StarletteRequest,
    exc: Exception,
) -> JSONResponse:
    """Return HTTP 400 for a rejected user/registry-controlled URL."""
    reason = getattr(exc, "reason", "URL failed validation")
    return JSONResponse(
        status_code=400,
        content={"detail": f"URL rejected by security policy: {reason}"},
    )


app.add_exception_handler(UrlValidationError, _url_validation_exception_handler)

# Register public, anonymous per-record endpoints (ARD catalog url targets, issue #1294)
app.include_router(public_record_router, prefix="/api", tags=["Public Records"])


# Customize OpenAPI schema to add security schemes
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )

    # Add security schemes
    openapi_schema["components"]["securitySchemes"] = {
        "Bearer": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "JWT Bearer token obtained from Keycloak OAuth2 authentication. "
            "Include in Authorization header as: `Authorization: Bearer <token>`",
        }
    }

    # Apply Bearer security to all endpoints except auth, health, and public discovery endpoints
    for path, path_item in openapi_schema["paths"].items():
        # Skip authentication, health check, and public discovery endpoints
        if (
            path.startswith("/api/auth/")
            or path == "/health"
            or path.startswith("/.well-known/")
            or path.startswith("/api/public/")
        ):
            continue

        # Apply Bearer security to all methods in this path
        for method in path_item:
            if method in ["get", "post", "put", "delete", "patch"]:
                if "security" not in path_item[method]:
                    path_item[method]["security"] = [{"Bearer": []}]

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi  # type: ignore[method-assign]  # standard FastAPI pattern for overriding the OpenAPI schema generator


# Add user info endpoint for React auth context
@app.get("/api/auth/me")
async def get_current_user(user_context: dict[str, Any] = Depends(nginx_proxied_auth)):
    """Get current user information for React auth context"""
    # Get user's scopes
    user_scopes = user_context.get("scopes", [])

    # UI permissions are already derived by nginx_proxied_auth/_derive_user_context
    # and carried on user_context — reuse them instead of re-querying the scope
    # repo here, which previously ran a second per-scope fan-out per /me call.
    ui_permissions = user_context.get("ui_permissions", {})

    # Return user info with scopes and UI permissions for token generation
    return {
        "username": user_context["username"],
        "auth_method": user_context.get("auth_method", "basic"),
        "provider": user_context.get("provider"),
        "scopes": user_scopes,
        "groups": user_context.get("groups", []),
        "can_modify_servers": user_context.get("can_modify_servers", False),
        "is_admin": user_context.get("is_admin", False),
        # Read-only admin (issue #2099): sees every asset, changes nothing.
        "view_all": can_view_all(user_context),
        # Tool access listing (issue #2102): whether owners who are not admins
        # see their own servers' tools, so the UI can show or hide the links.
        "tool_access_owner_view": settings.tool_access_owner_view == "owned",
        # The caller's own account id and its login provider, as recorded on
        # the assets they create. None when the caller has no account id.
        "owner_id": caller_owner_id(user_context),
        "owner_provider": caller_owner_provider(user_context),
        # OWNERSHIP_ID_MATCH_MODE: how records without an owner id are matched.
        "id_match_mode": current_id_match_mode().value,
        "ui_permissions": ui_permissions,
        "accessible_servers": user_context.get("accessible_servers", []),
        "accessible_services": user_context.get("accessible_services", []),
        "accessible_agents": user_context.get("accessible_agents", []),
    }


# Basic health check endpoint
@app.get("/health")
async def health_check():
    """Simple health check for load balancers and monitoring.

    Anonymous by design (load-balancer / container probes hit it without a
    session), so it must NOT disclose deployment topology. The deployment_mode /
    registry_mode / nginx_updates_enabled feature surface was reconnaissance data
    that duplicated what GET /api/config exposes; it now lives only behind the
    authenticated /api/config endpoint. Probes rely on the HTTP status, not the
    body, so trimming these fields does not affect health checking.
    """
    from registry.services.agent_batch_worker import get_agent_batch_worker

    return {
        "status": "healthy",
        "service": "mcp-gateway-registry",
        "batch_worker": get_agent_batch_worker().health(),
    }


# Version endpoint for UI
# System endpoints (version, stats) moved to registry/api/system_routes.py


# Serve React static files
FRONTEND_BUILD_PATH = Path(__file__).parent.parent / "frontend" / "build"

# Cache the modified index.html content for path-based routing
# Read once at startup instead of on every request
_CACHED_INDEX_HTML: str | None = None
_ROOT_PATH: str = os.environ.get("ROOT_PATH", "")


def _build_cached_index_html() -> str | None:
    """Read index.html; under ROOT_PATH, inject <base> and rewrite absolute asset paths.

    Create React App (with homepage="/") emits absolute asset URLs like
    /static/js/main.*.js and /favicon.ico. A <base> tag alone does not affect
    absolute paths, so when ROOT_PATH is set (path-based routing) we must also
    rewrite those URLs to include the prefix. Without this, the browser
    requests e.g. https://host/static/js/... which bypasses the ingress rule
    that only routes /<ROOT_PATH>/* to the app, and 404s.

    The result is the template that ``_render_index_response`` writes the UI
    title and branded icons into on every request.

    Returns:
        The HTML string (rewritten when ROOT_PATH is set), or None when the
        build has no index.html.
    """
    index_path = FRONTEND_BUILD_PATH / "index.html"
    if not index_path.exists():
        return None

    check_root_path(_ROOT_PATH)

    with open(index_path, encoding="utf-8") as f:
        html_content = f.read()

    if len(html_content) > MAX_TEMPLATE_CHARS:
        logger.error(
            "index.html is %d characters, over the %d limit for the title and icon rewrite; "
            "serving it unchanged",
            len(html_content),
            MAX_TEMPLATE_CHARS,
        )
        return None

    if not _ROOT_PATH:
        return html_content

    prefix = _ROOT_PATH.rstrip("/")

    # Rewrite absolute asset references to include ROOT_PATH
    html_content = html_content.replace('="/static/', f'="{prefix}/static/')
    html_content = html_content.replace('="/favicon.ico"', f'="{prefix}/favicon.ico"')
    html_content = html_content.replace('="/rum.js"', f'="{prefix}/rum.js"')
    html_content = html_content.replace('="/branding/', f'="{prefix}/branding/')

    # Inject <base> tag if not already present (for React Router relative links)
    if "<base" not in html_content:
        base_href = f"{prefix}/"
        base_tag = f'<base href="{base_href}">'
        html_content = html_content.replace("<head>", f"<head>\n    {base_tag}")

    return html_content


def _render_index_html(
    template: str,
) -> str:
    """Write the UI title and branded icons into the SPA shell (sync: reads the manifest)."""
    favicon, apple_touch_icon = read_branded_icons(settings.branding_dir)
    return render_index_html(
        template,
        ui_title=settings.effective_ui_title,
        root_path=_ROOT_PATH,
        favicon=favicon,
        apple_touch_icon=apple_touch_icon,
    )


@app.get("/rum.js")
async def serve_rum_js():
    """Serve the customer RUM snippet as JavaScript.

    Registered unconditionally (not gated on the frontend build directory) so
    the route exists in every deployment mode. The container entrypoint writes
    the file (empty stub when unconfigured); if it is missing, we return an
    empty stub inline so the request never 404s or falls through to the SPA
    catch-all. Public, like other static assets.
    """
    headers = {"Cache-Control": "public, max-age=300"}
    rum_path = FRONTEND_BUILD_PATH / "rum.js"
    if not rum_path.exists():
        return Response(
            content="// no RUM snippet configured\n",
            media_type="application/javascript",
            headers=headers,
        )
    return FileResponse(rum_path, media_type="application/javascript", headers=headers)


# Static UI assets, not an API: kept out of the OpenAPI schema (api/openapi.json).
@app.api_route(
    f"/{BRANDING_PATH_SEGMENT}/{{name:path}}",
    methods=["GET", "HEAD"],
    include_in_schema=False,
)
def serve_branding_file(
    name: str,
) -> Response:
    """Serve a runtime UI branding file from the branding folder.

    Registered unconditionally (like /rum.js) so the route exists whether or
    not the React build is present, and before the SPA catch-all so a
    /branding/... request never falls through to index.html. Public: the login
    page needs the logo and theme before anyone signs in.

    The ``path`` converter captures everything under /branding/ so names with
    a slash are rejected here with a 404 instead of reaching the SPA. Files are
    read from disk on every request (never cached in memory), so an edited
    ConfigMap shows up without a restart. The handler is sync so FastAPI runs
    the file read in its threadpool rather than on the event loop.

    Args:
        name: Requested file name; must be a bare allowed branding file name.

    Returns:
        The file, or the built-in default for a missing manifest.json or
        theme.css.

    Raises:
        HTTPException: 404 for a disallowed name, a missing file without a
            default, or a file that is refused (escapes the folder, too
            large, not a regular file, changed while being opened).
    """
    content_type = branding_content_type(name)
    if content_type is None:
        raise HTTPException(status_code=404)

    headers = branding_response_headers(content_type)
    try:
        content = read_branding_file(settings.branding_dir, name)
    except FileNotFoundError:
        default_content = DEFAULT_BRANDING_FILES.get(name)
        if default_content is None:
            raise HTTPException(status_code=404) from None
        return Response(content=default_content, media_type=content_type, headers=headers)
    except BrandingFileRefusedError as e:
        logger.warning("Branding: refusing to serve %s: %s", name, e)
        raise HTTPException(status_code=404) from None

    return Response(content=content, media_type=content_type, headers=headers)


GATEWAY_PROXY_DISABLED_BODY: dict[str, str] = {
    "error": "gateway_proxy_disabled",
    "message": (
        "Gateway proxy is disabled in registry-only mode. Connect directly to the "
        "MCP server using the proxy_pass_url from server registration."
    ),
    "deployment_mode": "registry-only",
    "hint": "Use GET /api/servers/{path} to retrieve the proxy_pass_url for direct connection.",
}


async def _gateway_proxy_disabled_response(
    full_path: str,
) -> JSONResponse | None:
    """Return the registry-only 503 when a path targets a proxied server or agent.

    In with-gateway mode nginx owns the registered MCP server and A2A agent
    paths, so this never fires. In registry-only mode no proxy location blocks
    are generated and the request falls through to the SPA catch-all. Serving
    index.html to an MCP client would be wrong, so the documented JSON 503 is
    returned instead.

    Only paths whose first segment is a registered server or one of the nginx
    proxy namespaces (PROXY_ROUTE_PREFIXES) are rejected. Everything else is a
    registry route or an SPA route and must be served normally.

    Args:
        full_path: Request path without a leading slash, as captured by the
            SPA catch-all route.

    Returns:
        A 503 JSONResponse for proxy targets, or None to let the SPA serve it.
    """
    if settings.nginx_updates_enabled:
        return None

    first_segment = full_path.strip("/").split("/")[0]
    if not first_segment:
        return None

    # Agent, virtual-server and gateway REST/skill paths are nginx proxy
    # namespaces, never registry app routes, so the prefix alone is enough.
    # Reaching the app means nginx had no location block for the request:
    # agent routing is off in registry-only mode, and a virtual server or
    # skill registered after startup gets no block because registry-only mode
    # skips nginx reloads.
    if first_segment in PROXY_ROUTE_PREFIXES:
        return JSONResponse(status_code=503, content=GATEWAY_PROXY_DISABLED_BODY)

    try:
        server_info = await server_service.get_server_info(f"/{first_segment}")
    except Exception:
        logger.exception("Failed to look up server for registry-only path check")
        return None

    if server_info is None:
        return None

    logger.debug("Registry-only mode: returning 503 for proxy path %s", full_path)
    return JSONResponse(status_code=503, content=GATEWAY_PROXY_DISABLED_BODY)


if FRONTEND_BUILD_PATH.exists():
    # Build the cached HTML at import time
    _CACHED_INDEX_HTML = _build_cached_index_html()
    # Mount static files at the unprefixed path; nginx's own ROOT_PATH-prefixed
    # static location handles the prefixed request and never reaches this app.
    app.mount("/static", StaticFiles(directory=FRONTEND_BUILD_PATH / "static"), name="static")

    # Serve React app for all other routes (SPA)
    @app.get("/{full_path:path}")
    async def serve_react_app(full_path: str):
        """Serve React app for all non-API routes"""
        # Import here to avoid circular dependency
        from registry.constants import REGISTRY_CONSTANTS

        # Don't serve React for API routes, Anthropic registry API, health checks, well-known discovery endpoints, and static files
        anthropic_api_prefix = f"{REGISTRY_CONSTANTS.ANTHROPIC_API_VERSION}/"
        if (
            full_path.startswith("api/")
            or full_path.startswith(anthropic_api_prefix)
            or full_path.startswith("health")
            or full_path.startswith(".well-known/")
            or full_path.startswith("static/")
        ):  # Let static files mount handle these
            raise HTTPException(status_code=404)

        # In registry-only mode there is no gateway to proxy through, so a
        # request for a registered server (or an agent route) gets a clear JSON
        # 503 rather than the SPA shell.
        proxy_disabled = await _gateway_proxy_disabled_response(full_path)
        if proxy_disabled is not None:
            return proxy_disabled

        if _CACHED_INDEX_HTML is not None:
            # no-cache: the title and icons can change without a restart, so a
            # browser or proxy must revalidate instead of reusing a stored page.
            return HTMLResponse(
                content=await asyncio.to_thread(_render_index_html, _CACHED_INDEX_HTML),
                headers={"Cache-Control": "no-cache"},
            )

        return FileResponse(FRONTEND_BUILD_PATH / "index.html")
else:
    logger.warning(
        "React build directory not found. Serve React app separately during development."
    )

    # Serve legacy templates and static files during development
    from fastapi.templating import Jinja2Templates

    app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")
    templates = Jinja2Templates(directory=settings.templates_dir)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "registry.main:app",
        host=settings.bind_host,  # nosec B104 - dual-stack IPv4+IPv6 by default
        port=7860,
        reload=True,
        log_level="info",
        proxy_headers=True,
        # Loopback-only: trust forwarded headers only from a local peer so
        # request.client can never be set from a caller-supplied X-Forwarded-For.
        # See docker/registry-entrypoint.sh for the full rationale.
        forwarded_allow_ips="127.0.0.1,::1",
    )
