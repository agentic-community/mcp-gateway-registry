"""Configuration API endpoint for deployment mode awareness."""

import json
import logging
import time
from datetime import UTC
from enum import Enum
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from ..auth.dependencies import enhanced_auth
from ..core.config import DeploymentMode, RegistryMode, settings
from ..core.metrics import CONFIG_EXPORT_REQUESTS, CONFIG_VIEW_REQUESTS
from ..schemas.registry_card import LifecycleStatus
from ..utils.request_utils import get_client_ip

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Rate limiting state (in-memory sliding window, per-user)
#
# NOTE (cross-replica limitation): this window is PROCESS-LOCAL. With multiple
# registry replicas behind a load balancer, an attacker (or a compromised admin
# session) can multiply the effective limit by fanning requests across replicas,
# and a replica restart resets the window. It is a courtesy throttle, not a
# security control. The primary protection for the sensitive export is the
# deny-by-default confirmation gate in export_config(); a shared/distributed
# limiter (e.g. backed by the datastore) is the follow-up hardening if a hard
# cluster-wide cap is required.
# ---------------------------------------------------------------------------
_rate_limit_cache: dict[str, list[float]] = {}
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60


# ---------------------------------------------------------------------------
# Configuration group definitions — 16 groups, ordered 1-16
# Groups may contain optional "subgroups" for nested display (e.g. Identity Providers)
# Each field tuple: (settings_attr_name, display_label, is_sensitive)
# ---------------------------------------------------------------------------
CONFIG_GROUPS: dict[str, dict[str, Any]] = {
    "deployment": {
        "title": "Deployment Mode",
        "order": 1,
        "fields": [
            ("deployment_mode", "Deployment Mode", False),
            ("registry_mode", "Registry Mode", False),
            ("internal_only_deployment", "Internal-Only Deployment", False),
            ("internal_deployment_type", "Internal Deployment Type", False),
            ("nginx_updates_enabled", "Nginx Updates Enabled", False),
            ("bind_host", "Bind Host", False),
            ("show_servers_tab", "Show MCP Servers Tab", False),
            ("show_virtual_servers_tab", "Show Virtual MCP Servers Tab", False),
            ("show_skills_tab", "Show Skills Tab", False),
            ("show_agents_tab", "Show Agents Tab", False),
            ("effective_ui_title", "UI Title", False),
        ],
    },
    "storage": {
        "title": "Storage Backend",
        "order": 2,
        "fields": [
            ("storage_backend", "Storage Backend", False),
            ("documentdb_host", "DocumentDB Host", False),
            ("documentdb_port", "DocumentDB Port", False),
            ("documentdb_database", "DocumentDB Database", False),
            ("documentdb_namespace", "DocumentDB Namespace", False),
            ("documentdb_use_tls", "Use TLS", False),
            ("documentdb_use_iam", "Use IAM Auth", False),
            ("documentdb_username", "Username", True),
            ("documentdb_password", "Password", True),
        ],
    },
    "auth": {
        "title": "Authentication",
        "order": 3,
        "fields": [
            ("auth_provider", "Auth Provider", False),
            ("auth_server_url", "Auth Server URL", False),
            ("auth_server_external_url", "Auth Server External URL", False),
            ("session_max_age_seconds", "Session Max Age", False),
            ("session_cookie_secure", "Secure Cookie", False),
            ("session_cookie_domain", "Cookie Domain", False),
            ("ide_oauth_client_id", "IDE OAuth Client ID", False),
            ("ide_oauth_callback_port", "IDE OAuth Callback Port", False),
            ("ide_connect_scope", "Claude Code Connect Scope", False),
            ("per_server_prm_all_providers", "Per-server PRM for All Providers", False),
            ("registry_static_token_auth_enabled", "Static Token Auth Enabled", False),
            ("registry_api_token", "Registry API Token", True),
            ("registry_api_keys", "Registry API Keys", True),
            ("max_tokens_per_user_per_hour", "JWT Token Vending Rate Limit (per user/hour)", False),
            ("mcp_token_default_ttl_hours", "MCP Token Default TTL (hours)", False),
            ("mcp_token_max_ttl_hours", "MCP Token Max TTL (hours)", False),
            ("m2m_direct_registration_enabled", "M2M Direct Registration Enabled", False),
            # Tool-level access control (issue #1026)
            ("mcp_tools_list_filter_enabled", "MCP tools/list Filter Enabled", False),
            ("mcp_proxy_max_body_bytes", "MCP Proxy Max Body Bytes", False),
            ("mcp_proxy_timeout", "MCP Proxy Timeout (seconds)", False),
            ("propagate_trace_context_to_backends", "Propagate Trace Context to Backends", False),
            ("tool_filter_audit_log_level", "Tool Filter Audit Log Level", False),
            # Tool access listing (issue #2102)
            ("tool_access_owner_view", "Tool Access Owner View", False),
            # How records without an owner account id are matched to owners
            ("ownership_id_match_mode", "Ownership Id Match Mode", False),
            ("internal_token_ttl_seconds", "MCP Proxy Token TTL (seconds)", False),
            ("internal_token_leeway_seconds", "MCP Proxy Token Leeway (seconds)", False),
            ("secret_key", "Secret Key", True),
        ],
    },
    "identity_providers": {
        "title": "Identity Providers",
        "order": 4,
        "fields": [
            ("idp_group_filter_prefix", "Group Filter Prefixes (comma-separated)", False),
            ("allowed_idp_groups", "Allowed IdP Groups (comma-separated, blank = auto)", False),
        ],
        "subgroups": [
            {
                "id": "keycloak",
                "title": "Keycloak",
                "fields": [
                    ("keycloak_enabled", "Enabled", False),
                    ("keycloak_url", "Internal URL", False),
                    ("keycloak_external_url", "External URL", False),
                    ("keycloak_realm", "Realm", False),
                    ("keycloak_client_id", "Client ID", True),
                    ("keycloak_client_secret", "Client Secret", True),
                    ("keycloak_admin", "Admin Username", True),
                    ("keycloak_admin_password", "Admin Password", True),
                    ("keycloak_m2m_client_id", "M2M Client ID", True),
                    ("keycloak_m2m_client_secret", "M2M Client Secret", True),
                ],
            },
            {
                "id": "okta",
                "title": "Okta",
                "fields": [
                    ("okta_enabled", "Enabled", False),
                    ("okta_domain", "Domain", False),
                    ("okta_client_id", "Client ID", True),
                    ("okta_client_secret", "Client Secret", True),
                    ("okta_m2m_client_id", "M2M Client ID", True),
                    ("okta_m2m_client_secret", "M2M Client Secret", True),
                    ("okta_api_token", "API Token", True),
                    ("okta_auth_server_id", "Auth Server ID", False),
                ],
            },
            {
                "id": "entra",
                "title": "Microsoft Entra ID",
                "fields": [
                    ("entra_enabled", "Enabled", False),
                    ("entra_tenant_id", "Tenant ID", False),
                    ("entra_client_id", "Client ID", True),
                    ("entra_client_secret", "Client Secret", True),
                    ("entra_group_admin_id", "Admin Group ID", False),
                    ("entra_scope_format", "Scope Format (v1/v2)", False),
                    ("entra_application_id_uri", "Application ID URI", False),
                    ("entra_login_base_url", "Login Base URL", False),
                ],
            },
            {
                "id": "pingfederate",
                "title": "PingFederate",
                "fields": [
                    ("pingfederate_enabled", "Enabled", False),
                    ("pingfederate_base_url", "Base URL", False),
                    ("pingfederate_client_id", "Client ID", False),
                    ("pingfederate_client_secret", "Client Secret", True),
                    ("pingfederate_m2m_client_id", "M2M Client ID", False),
                    ("pingfederate_m2m_client_secret", "M2M Client Secret", True),
                    ("pingfederate_groups_claim", "Groups Claim Name", False),
                ],
            },
            {
                "id": "oidc",
                "title": "OpenID Connect",
                "fields": [
                    ("oidc_enabled", "Enabled", False),
                    ("oidc_issuer", "Issuer", False),
                    ("oidc_client_id", "Client ID", True),
                    ("oidc_client_secret", "Client Secret", True),
                    ("oidc_allowed_audiences", "Allowed Audiences", False),
                ],
            },
        ],
    },
    "embeddings": {
        "title": "Embeddings / Vector Search",
        "order": 5,
        "fields": [
            ("embeddings_provider", "Provider", False),
            ("embeddings_model_name", "Model Name", False),
            ("embeddings_model_dimensions", "Dimensions", False),
            ("embeddings_aws_region", "AWS Region", False),
            ("vector_search_ef_search", "Vector Search EF", False),
            ("search_log_query_text", "Log Raw Search Query", False),
            ("search_exact_term_first_enabled", "Exact Term First", False),
            ("embeddings_api_key", "API Key", True),
            ("embeddings_secret_key", "Secret Key", True),
            ("embeddings_auth_mode", "Auth Mode", False),
            ("embeddings_idp_token_endpoint", "IdP Token Endpoint", False),
            ("embeddings_idp_client_id", "IdP Client ID", False),
            ("embeddings_idp_client_secret", "IdP Client Secret", True),
            ("embeddings_idp_scope", "IdP Scope", False),
            ("embeddings_idp_timeout_seconds", "IdP Timeout (s)", False),
            ("embeddings_request_timeout_seconds", "Request Timeout (s)", False),
            ("embeddings_max_retries", "Max Retries", False),
            ("embeddings_retry_max_input_chars", "Retry Trim Target (chars)", False),
            # Raw slots, not the embeddings_extra_headers property: every
            # CONFIG_GROUPS value must stay a scalar for the exporters (issue #1819).
            ("embeddings_extra_header_1", "Extra Header 1", False),
            ("embeddings_extra_header_2", "Extra Header 2", False),
            ("embeddings_extra_header_3", "Extra Header 3", False),
            ("embeddings_extra_header_4", "Extra Header 4", False),
            ("embeddings_extra_header_5", "Extra Header 5", False),
        ],
    },
    "health_check": {
        "title": "Health Checks",
        "order": 6,
        "fields": [
            ("health_check_interval_seconds", "Check Interval", False),
            ("health_check_timeout_seconds", "Check Timeout", False),
            ("tool_refresh_enabled", "Tool Refresh Enabled", False),
            ("tool_refresh_every_cycles", "Tool Refresh Every N Cycles", False),
            ("tool_fetch_max_concurrency", "Max Concurrent Tool Fetches", False),
        ],
    },
    "websocket": {
        "title": "WebSocket Settings",
        "order": 7,
        "fields": [
            ("max_websocket_connections", "Max Connections", False),
            ("websocket_send_timeout_seconds", "Send Timeout", False),
            ("websocket_broadcast_interval_ms", "Broadcast Interval", False),
            ("websocket_max_batch_size", "Max Batch Size", False),
            ("websocket_cache_ttl_seconds", "Cache TTL", False),
        ],
    },
    "security_servers": {
        "title": "Security Scanning (MCP Servers)",
        "order": 8,
        "fields": [
            ("security_scan_enabled", "Scan Enabled", False),
            ("security_scan_on_registration", "Scan on Registration", False),
            ("security_block_unsafe_servers", "Block Unsafe", False),
            ("security_allow_unsafe_servers", "Allow Unsafe, Block Tools", False),
            ("security_block_on_scan_failure", "Block on Scan Failure (all asset types)", False),
            ("security_analyzers", "Analyzers", False),
            ("security_scan_timeout", "Scan Timeout", False),
            ("security_add_pending_tag", "Add Pending Tag", False),
            ("mcp_scanner_llm_api_key", "LLM API Key", True),
        ],
    },
    "security_agents": {
        "title": "Security Scanning (Agents)",
        "order": 9,
        "fields": [
            ("agent_security_scan_enabled", "Scan Enabled", False),
            ("agent_security_scan_on_registration", "Scan on Registration", False),
            ("agent_security_block_unsafe_agents", "Block Unsafe", False),
            ("agent_security_analyzers", "Analyzers", False),
            ("agent_security_scan_timeout", "Scan Timeout", False),
            ("agent_security_add_pending_tag", "Add Pending Tag", False),
            ("a2a_scanner_llm_api_key", "LLM API Key", True),
        ],
    },
    "audit": {
        "title": "Audit Logging",
        "order": 10,
        "fields": [
            ("audit_log_enabled", "Enabled", False),
            ("audit_log_dir", "Log Directory", False),
            ("audit_log_rotation_hours", "Rotation Hours", False),
            ("audit_log_rotation_max_mb", "Max Size (MB)", False),
            ("audit_log_local_retention_hours", "Local Retention Hours", False),
            ("audit_log_mongodb_enabled", "MongoDB Enabled", False),
            ("audit_log_mongodb_ttl_days", "MongoDB TTL Days", False),
            ("audit_log_require_durable", "Require Durable Sink", False),
            ("audit_log_health_checks", "Log Health Checks", False),
            ("audit_log_static_assets", "Log Static Assets", False),
        ],
    },
    "federation": {
        "title": "Federation",
        "order": 11,
        "fields": [
            ("registry_id", "Registry ID", False),
            ("federation_static_token_auth_enabled", "Static Token Auth Enabled", False),
            ("federation_static_token", "Federation Static Token", True),
        ],
    },
    "ans": {
        "title": "ANS (Agent Name Service)",
        "order": 12,
        "fields": [
            ("ans_integration_enabled", "ANS Enabled", False),
            ("ans_api_endpoint", "API Endpoint", False),
            ("ans_api_key", "API Key", True),
            ("ans_api_secret", "API Secret", True),
            ("ans_api_timeout_seconds", "API Timeout (s)", False),
            ("ans_sync_interval_hours", "Sync Interval (hours)", False),
            ("ans_verification_cache_ttl_seconds", "Cache TTL (s)", False),
        ],
    },
    "discovery": {
        "title": "Well-Known Discovery",
        "order": 13,
        "fields": [
            ("enable_wellknown_discovery", "Enabled", False),
            ("wellknown_cache_ttl", "Cache TTL", False),
            ("ard_catalog_enabled", "ARD Catalog Enabled", False),
            ("ard_registry_enabled", "ARD Registry Adapter", False),
            ("ard_publisher_domain", "ARD Publisher Domain", False),
            ("ard_catalog_default_namespace", "ARD URN Namespace", False),
            ("ard_catalog_max_entries_per_type", "ARD Catalog Max Entries Per Type", False),
        ],
    },
    "otel": {
        "title": "OpenTelemetry / OTLP",
        "order": 14,
        "fields": [
            ("otel_otlp_endpoint", "OTLP Endpoint", False),
            ("otel_otlp_export_interval_ms", "Export Interval (ms)", False),
            ("otel_exporter_otlp_metrics_temporality_preference", "Metrics Temporality", False),
            ("otel_metric_export_interval_ms", "OTel Metric Export Interval (ms)", False),
            ("metrics_legacy_http_post", "Legacy HTTP POST Path (deprecated)", False),
        ],
    },
    "telemetry": {
        "title": "Telemetry",
        "order": 15,
        "fields": [
            ("telemetry_enabled", "Telemetry Enabled", False),
            ("telemetry_opt_out", "Heartbeat Opt-Out", False),
            ("telemetry_heartbeat_interval_minutes", "Heartbeat Interval (minutes)", False),
            ("telemetry_debug", "Debug Mode", False),
            ("telemetry_endpoint", "Collector Endpoint", False),
            ("telemetry_imds_probe_disabled", "Telemetry: Disable IMDS Probe", False),
            ("mcp_cloud_provider", "Cloud Provider Override", False),
        ],
    },
    "demo_server": {
        "title": "Demo Server Configuration",
        "order": 16,
        "fields": [
            ("disable_ai_registry_tools_server", "Disable AI Registry Tools Server", False),
        ],
    },
    "registration_webhook": {
        "title": "Registration Webhook (Notifications)",
        "order": 17,
        "fields": [
            ("registration_webhook_url", "Webhook URL", False),
            ("registration_webhook_auth_header", "Auth Header Name", False),
            ("registration_webhook_auth_token", "Auth Token", True),
            ("registration_webhook_timeout_seconds", "Timeout (s)", False),
            ("registration_webhook_signing_secret", "Signing Secret", True),
            ("registration_enforced_status", "Enforced Initial Status", False),
            ("allow_caller_supplied_asset_id", "Allow Caller-Supplied Asset ID", False),
        ],
    },
    "registration_gate": {
        "title": "Registration Gate (Admission Control)",
        "order": 18,
        "fields": [
            ("registration_gate_enabled", "Gate Enabled", False),
            ("registration_gate_url", "Gate URL", False),
            ("registration_gate_auth_type", "Auth Type", False),
            ("registration_gate_auth_credential", "Auth Credential", True),
            ("registration_gate_auth_header_name", "Auth Header Name", False),
            ("registration_gate_timeout_seconds", "Timeout (s)", False),
            ("registration_gate_max_retries", "Max Retries", False),
            ("registration_gate_oauth2_token_url", "OAuth2 Token URL", False),
            ("registration_gate_oauth2_client_id", "OAuth2 Client ID", False),
            ("registration_gate_oauth2_client_secret", "OAuth2 Client Secret", True),
            ("registration_gate_oauth2_scope", "OAuth2 Scope", False),
        ],
    },
    "app_log": {
        "title": "Application Logging",
        "order": 19,
        "fields": [
            ("app_log_dir", "Log File Directory", False),
            ("app_log_file_format", "Log File Format (json|text)", False),
            ("app_log_centralized_enabled", "Centralized Enabled", False),
            ("app_log_centralized_ttl_days", "Centralized TTL Days", False),
            ("app_log_level", "Log Level", False),
            ("app_log_max_bytes", "Max Log File Size (bytes)", False),
            ("app_log_backup_count", "Rotated Backup Count", False),
            ("app_log_excluded_loggers", "Excluded Loggers", False),
        ],
    },
    "github_auth": {
        "title": "GitHub Private Repo Auth",
        "order": 20,
        "fields": [
            ("github_pat", "Personal Access Token", True),
            ("github_app_id", "GitHub App ID", False),
            ("github_app_installation_id", "GitHub App Installation ID", False),
            ("github_app_private_key", "GitHub App Private Key", True),
            ("github_extra_hosts", "Extra GitHub Hosts", False),
            ("github_api_base_url", "API Base URL", False),
        ],
    },
    "registration_dedup": {
        "title": "Registration Deduplication",
        "order": 21,
        "fields": [
            ("dedup_registration_hint_enabled", "UI Hint Enabled", False),
            ("dedup_score_threshold", "Score Threshold (override)", False),
            ("effective_dedup_score_threshold", "Score Threshold (in force)", False),
            ("dedup_threshold_source", "Score Threshold Source", False),
            ("dedup_max_suggestions", "Max Suggestions", False),
        ],
    },
    "agent_batch": {
        "title": "Agent Batch API",
        "order": 22,
        "fields": [
            ("batch_worker_enabled", "Worker Enabled", False),
            ("batch_max_operations_per_job", "Max Operations Per Job", False),
            ("batch_max_concurrent_jobs_per_user", "Max Concurrent Jobs Per User", False),
            ("batch_job_retention_days", "Job Retention (days)", False),
            ("batch_worker_poll_interval_seconds", "Worker Poll Interval (s)", False),
            ("batch_worker_lease_ttl_seconds", "Worker Lease TTL (s)", False),
            ("batch_worker_lease_heartbeat_seconds", "Worker Lease Heartbeat (s)", False),
            ("batch_max_request_bytes", "Max Request Bytes", False),
        ],
    },
    "custom_entity_types": {
        "title": "Custom Entity Types",
        "order": 23,
        "fields": [
            ("custom_entity_types_enabled", "Enabled", False),
            ("custom_type_cache_ttl_seconds", "Descriptor Cache TTL (s)", False),
            ("max_custom_records_per_type", "Max Records Per Type (0 = unlimited)", False),
            ("max_custom_types", "Max Custom Types (0 = unlimited)", False),
        ],
    },
    "openapi_mcp": {
        "title": "OpenAPI MCP Servers",
        "order": 31,
        "fields": [
            ("openapi_mcp_enabled", "Enabled", False),
            ("openapi_mcp_internal_url", "Container URL", False),
            ("openapi_mcp_sync_secret", "Sync Secret", True),
            ("openapi_mcp_max_servers", "Max Servers", False),
            ("openapi_mcp_max_targets_per_server", "Max Targets Per Server", False),
            ("openapi_mcp_max_tools_per_target", "Max Tools Per Target", False),
            ("openapi_mcp_spec_max_bytes", "Max Spec Size (bytes)", False),
            ("openapi_mcp_reconcile_interval_seconds", "Reconcile Interval (s)", False),
        ],
    },
    "skills": {
        "title": "Skills",
        "order": 32,
        "fields": [
            ("skill_frontmatter_validation_enabled", "SKILL.md Frontmatter Validation", False),
            ("skill_update_refetch_enabled", "Refetch Skill Content on Update", False),
        ],
    },
    "update_check": {
        "title": "Update Check",
        "order": 24,
        "fields": [
            ("update_check_enabled", "Enabled", False),
            ("update_check_interval_hours", "Poll Interval (hours)", False),
        ],
    },
    "egress_credential_vault": {
        "title": "Egress Credential Vault",
        "order": 25,
        "fields": [
            ("egress_auth_enabled", "Enabled", False),
            ("secret_store_backend", "Secret Store Backend", False),
            ("egress_oauth_callback_base_url", "OAuth Callback Base URL", False),
            ("egress_token_refresh_skew_seconds", "Token Refresh Skew (s)", False),
            ("egress_refresh_worker_interval_seconds", "Refresh Worker Interval (s)", False),
            ("egress_state_ttl_seconds", "OAuth State TTL (s)", False),
            ("egress_pat_max_ttl_days", "PAT Max Lifetime (days)", False),
            ("egress_registry_internal_url", "Registry Internal Vend URL", False),
            ("egress_obo_allowed_audiences", "OBO Allowed Audiences", False),
            ("egress_obo_cache_enabled", "OBO Cache Enabled", False),
            ("egress_obo_cache_max_ttl_seconds", "OBO Cache Max TTL (s)", False),
            ("egress_obo_cache_expiry_skew_seconds", "OBO Cache Expiry Skew (s)", False),
            # trusted-IdP allowlist for the credentialed-OAuth SSRF profile; not
            # sensitive (hostnames only) but shown here because entries receive
            # client secrets and refresh tokens
            ("egress_oauth_trusted_idp_hosts", "Trusted IdP Hosts", False),
            # application-layer credential encryption (key is masked; only its
            # presence/absence is shown, never the value)
            ("egress_credential_encryption_key", "Credential Encryption Key", True),
            ("egress_credential_require_encrypted", "Require Encrypted (strict)", False),
            # secrets-manager backend
            ("secrets_manager_kms_key_id", "Secrets Manager KMS Key ID", True),
            ("secrets_manager_path_prefix", "Secrets Manager Path Prefix", False),
            # openbao backend
            ("openbao_addr", "OpenBao Address", False),
            ("openbao_namespace", "OpenBao Namespace", False),
            ("openbao_kv_mount", "OpenBao KV Mount", False),
            ("openbao_auth_method", "OpenBao Auth Method", False),
            ("openbao_role", "OpenBao Role", False),
            ("openbao_auth_mount", "OpenBao Auth Mount", False),
            # egress HTTP connection pooling (shared clients; not sensitive)
            ("egress_http_pool_max_connections", "HTTP Pool Max Connections", False),
            ("egress_http_pool_max_keepalive", "HTTP Pool Max Keep-Alive", False),
            ("egress_http_pool_keepalive_expiry_seconds", "HTTP Pool Keep-Alive Expiry (s)", False),
            ("egress_http_pool_connect_retries", "HTTP Pool Connect Retries", False),
            # forward-proxy egress for the SSRF-guarded clients. The boolean and
            # the CA-bundle PATH are shown; the proxy URL deliberately is NOT,
            # because HTTP_PROXY may embed basic-auth credentials
            # (http://user:pass@proxy:3128). The boolean answers "is this on".  # pragma: allowlist secret
            ("egress_forward_proxy_enabled", "Forward Proxy Enabled", False),
            ("egress_forward_proxy_ca_bundle", "Forward Proxy CA Bundle", False),
        ],
    },
    "a2a_reverse_proxy": {
        "title": "A2A Reverse-Proxy Mode",
        "order": 26,
        "fields": [
            ("a2a_reverse_proxy_enabled", "Enabled", False),
            ("ssrf_allowed_hosts", "SSRF Allowed Hosts", False),
            ("ssrf_allowed_cidrs", "SSRF Allowed CIDRs", False),
        ],
    },
    "rate_limiting": {
        "title": "Rate Limiting",
        "order": 27,
        "fields": [
            ("rate_limiting_enabled", "Enabled", False),
            ("rate_limit_backend", "Counter Backend", False),
            ("rate_limit_fail_open", "Fail Open on Backend Error", False),
            ("rate_limit_quarantine_fail_closed", "Quarantine Fail Closed", False),
            ("rate_limit_definitions_cache_ttl_seconds", "Definitions Cache TTL (seconds)", False),
            ("rate_limit_backend_timeout_ms", "Backend Op Timeout (ms)", False),
        ],
    },
    "frontend_observability": {
        "title": "Frontend Observability",
        "order": 28,
        "fields": [
            ("rum_snippet_b64", "RUM Snippet (base64)", True),
            ("rum_allowed_hosts", "RUM Allowed Hosts", False),
            ("ui_branding_dir", "UI Branding Folder", False),
        ],
    },
    "gateway_generic_proxy": {
        "title": "Gateway Generic Proxy",
        "order": 29,
        "fields": [
            ("gateway_generic_proxy_enabled", "Generic Proxy Enabled", False),
            ("gateway_canonical_namespace_enabled", "Canonical Namespace Enabled", False),
            ("gateway_proxy_prefix", "Proxy URL Prefix", False),
            ("gateway_proxy_allow_private_targets", "Allow Private Targets", False),
            ("gateway_generic_require_bearer_for_writes", "Require Bearer for Writes", False),
            ("gateway_generic_client_max_body_size", "Client Max Body Size (nginx)", False),
            ("generic_proxy_max_body_bytes", "Upstream Response Max Body Bytes", False),
            ("gateway_generic_max_concurrency", "Max Concurrency", False),
            ("gateway_generic_tls_verify", "TLS Verify", False),
            ("gateway_generic_stream_max_concurrency", "Streaming Max Concurrency", False),
            (
                "gateway_generic_acquire_timeout_seconds",
                "Stream Slot Acquire Timeout (seconds)",
                False,
            ),
            ("gateway_generic_stream_max_duration_seconds", "Stream Max Duration (seconds)", False),
            ("gateway_generic_stream_max_bytes", "Stream Max Bytes", False),
            ("gateway_generic_stream_read_timeout_seconds", "Stream Read Timeout (seconds)", False),
            ("gateway_egress_selfcheck_enabled", "Egress Self-Check Enabled", False),
        ],
    },
    "cimd": {
        "title": "CIMD Publisher",
        "order": 30,
        "fields": [
            ("cimd_publisher_enabled", "Enabled", False),
            ("cimd_cache_ttl", "Cache TTL (s)", False),
            ("cimd_client_name", "Client Name", False),
            ("cimd_redirect_uris", "Redirect URIs", False),
            ("cimd_scope", "Scope", False),
            ("cimd_logo_uri", "Logo URI", False),
            ("cimd_contacts", "Contacts", False),
        ],
    },
}


# ---------------------------------------------------------------------------
# Sensitive field patterns for automatic detection (defense-in-depth)
# ---------------------------------------------------------------------------
SENSITIVE_PATTERNS = (
    "_password",
    "_secret",
    "_api_key",
    "_token",
    "_key",
    "_credential",
)


def _is_sensitive_field(field_name: str) -> bool:
    """Check if a field should be treated as sensitive based on its name."""
    field_lower = field_name.lower()
    return any(pattern in field_lower for pattern in SENSITIVE_PATTERNS)


def _mask_sensitive_value(value: Any) -> str:
    """Mask a sensitive value for display.

    Returns "(not set)" for None/empty, "****" for ≤4 chars,
    first 4 chars + up to 8 asterisks for longer values.
    """
    if value is None or value == "":
        return "(not set)"
    str_value = str(value)
    if len(str_value) <= 4:
        return "****"
    return str_value[:4] + "*" * min(len(str_value) - 4, 8)


def _format_value(
    field_name: str,
    value: Any,
    is_sensitive: bool,
) -> dict[str, Any]:
    """Format a configuration value for the API response.

    Returns dict with keys: raw, display, is_masked, unit.
    Handles _seconds/_ms/_hours/_days/_mb suffixes and human-readable time.
    """
    if is_sensitive:
        return {
            "raw": None,
            "display": _mask_sensitive_value(value),
            "is_masked": True,
            "unit": None,
        }

    display = str(value)
    unit = None

    if field_name.endswith("_seconds"):
        unit = "seconds"
        if isinstance(value, int | float) and value >= 3600:
            hours = value / 3600
            display = f"{value} ({hours:.1f} hours)"
        elif isinstance(value, int | float) and value >= 60:
            minutes = value / 60
            display = f"{value} ({minutes:.0f} minutes)"
    elif field_name.endswith("_ms"):
        unit = "ms"
    elif field_name.endswith("_hours"):
        unit = "hours"
    elif field_name.endswith("_days"):
        unit = "days"
    elif field_name.endswith("_mb"):
        unit = "MB"

    return {
        "raw": value,
        "display": display,
        "is_masked": False,
        "unit": unit,
    }


def _get_field_value(field_name: str) -> Any:
    """Read a field value from the global settings instance.

    Extracts .value from Enum instances and handles the computed
    nginx_updates_enabled property.
    """
    value = getattr(settings, field_name, None)

    # Extract primitive from Enum
    if hasattr(value, "value"):
        value = value.value

    return value


# ---------------------------------------------------------------------------
# Rate limiter (in-memory sliding window)
# ---------------------------------------------------------------------------


def _check_rate_limit(user_id: str) -> bool:
    """Return True if the request is within the rate limit, False otherwise.

    Uses a per-user sliding window of RATE_LIMIT_WINDOW_SECONDS with a max
    of RATE_LIMIT_REQUESTS.
    """
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS

    if user_id not in _rate_limit_cache:
        _rate_limit_cache[user_id] = []

    # Prune timestamps outside the window
    _rate_limit_cache[user_id] = [t for t in _rate_limit_cache[user_id] if t > window_start]

    if len(_rate_limit_cache[user_id]) >= RATE_LIMIT_REQUESTS:
        return False

    _rate_limit_cache[user_id].append(now)
    return True


# ---------------------------------------------------------------------------
# Response cache (60-second TTL)
# ---------------------------------------------------------------------------
_config_cache: dict[str, Any] = {}
_config_cache_time: float = 0
CONFIG_CACHE_TTL_SECONDS = 60


def _get_cached_config_response() -> dict[str, Any]:
    """Return cached config response, rebuilding if TTL has expired."""
    global _config_cache, _config_cache_time

    now = time.time()
    if _config_cache and (now - _config_cache_time) < CONFIG_CACHE_TTL_SECONDS:
        return _config_cache

    _config_cache = _build_config_response()
    _config_cache_time = now
    return _config_cache


def _build_fields_list(
    field_defs: list[tuple[str, str, bool]],
) -> list[dict[str, Any]]:
    """Build a list of formatted field dicts from field definitions."""
    fields = []
    for field_name, display_name, is_sensitive in field_defs:
        value = _get_field_value(field_name)
        actual_sensitive = is_sensitive or _is_sensitive_field(field_name)
        formatted = _format_value(field_name, value, actual_sensitive)

        fields.append(
            {
                "key": field_name,
                "label": display_name,
                "value": formatted["display"],
                "raw_value": formatted["raw"],
                "is_masked": formatted["is_masked"],
                "unit": formatted["unit"],
            }
        )
    return fields


def _build_config_response() -> dict[str, Any]:
    """Build the full configuration response with grouped settings."""
    groups = []

    for group_id, group_def in sorted(
        CONFIG_GROUPS.items(),
        key=lambda x: x[1]["order"],
    ):
        fields = _build_fields_list(group_def["fields"])

        group_entry: dict[str, Any] = {
            "id": group_id,
            "title": group_def["title"],
            "order": group_def["order"],
            "fields": fields,
        }

        if "subgroups" in group_def:
            subgroups = []
            for sg in group_def["subgroups"]:
                sg_fields = _build_fields_list(sg["fields"])
                subgroups.append(
                    {
                        "id": sg["id"],
                        "title": sg["title"],
                        "fields": sg_fields,
                    }
                )
            group_entry["subgroups"] = subgroups

        groups.append(group_entry)

    return {
        "groups": groups,
        "total_groups": len(groups),
        "is_local_dev": settings.is_local_dev,
        # Recommended-but-optional settings that apply to this deployment, with
        # their configured status, so the UI can badge any that are unset. Sourced
        # from registry.core.recommended_config (same source as the startup warning
        # and the recommended-config metric). Never contains secret values.
        "recommendations": _build_recommendations(),
    }


def _build_recommendations() -> list[dict[str, Any]]:
    """Return applicable recommended-config entries with their configured status."""
    from registry.core.recommended_config import evaluate_recommendations

    return evaluate_recommendations(settings)


# ---------------------------------------------------------------------------
# GET /api/config/full — admin-only full configuration view
# ---------------------------------------------------------------------------


@router.get(
    "/full",
    summary="Get full registry configuration",
    description="Returns all configuration parameters grouped by category. Admin only.",
)
async def get_full_config(
    request: Request,
    user_context: Annotated[dict, Depends(enhanced_auth)],
) -> dict[str, Any]:
    """Get full configuration with grouped parameters."""
    if not user_context.get("is_admin", False):
        raise HTTPException(
            status_code=403,
            detail="Admin access required to view full configuration",
        )

    username = user_context.get("username", "unknown")

    if not _check_rate_limit(username):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
        )

    CONFIG_VIEW_REQUESTS.labels(user_type="admin").inc()

    # Audit log. Use the trusted-hop resolver so the recorded IP is the real
    # client behind the proxy, not the proxy's loopback peer.
    client_ip = get_client_ip(request)
    logger.info(
        "Config view requested by user=%s ip=%s groups=%s",
        username,
        client_ip,
        list(CONFIG_GROUPS.keys()),
    )

    audit_logger = getattr(request.app.state, "audit_logger", None)
    if audit_logger:
        try:
            import uuid
            from datetime import datetime

            from ..audit.models import (
                Action,
                Identity,
                RegistryApiAccessRecord,
            )
            from ..audit.models import (
                Request as AuditRequest,
            )
            from ..audit.models import (
                Response as AuditResponse,
            )

            record = RegistryApiAccessRecord(
                timestamp=datetime.now(UTC),
                request_id=str(uuid.uuid4()),
                identity=Identity(
                    # Prefer human-readable email for the audit record.
                    username=user_context.get("email") or username,
                    auth_method=user_context.get("auth_method", "unknown"),
                    is_admin=True,
                    credential_type="session_cookie",
                ),
                request=AuditRequest(
                    method="GET",
                    path="/api/config/full",
                    client_ip=client_ip,
                ),
                response=AuditResponse(status_code=200, duration_ms=0),
                action=Action(
                    operation="read",
                    resource_type="config",
                    description="Viewed full system configuration",
                ),
            )
            await audit_logger.log_event(record)
        except Exception:
            logger.debug("Could not write structured audit event for config_view", exc_info=True)

    response = _get_cached_config_response()
    # Append a live, read-only view of the current rate-limit definitions. These
    # are dynamic Mongo documents (not static settings), so they are fetched fresh
    # per request and never cached with the static config. Fail-soft: a lookup
    # error must not break the whole config view.
    rate_limit_group = await _build_rate_limit_definitions_group()
    if rate_limit_group is not None:
        response = dict(response)
        response["groups"] = [*response["groups"], rate_limit_group]
        response["total_groups"] = len(response["groups"])
    return response


async def _build_rate_limit_definitions_group() -> dict[str, Any] | None:
    """Build a read-only config group listing the current rate-limit definitions.

    Returns a group whose fields are one-per-definition (``key``/``label`` = the
    definition id, ``value`` = a human summary). Returns an empty-fields group when
    none exist, or None on error (fail-soft so the config view still renders).
    """
    try:
        from ..rate_limiting.definitions_repository import DefinitionsRepository

        repository = DefinitionsRepository()
        definitions = await repository.list_all()
    except Exception as exc:
        logger.warning("Could not load rate-limit definitions for config view: %s", exc)
        return None

    fields: list[dict[str, Any]] = []
    for d in sorted(definitions, key=lambda x: x.build_id()):
        state = "enabled" if d.enabled else "disabled"
        # Caller (group) defs carry per-caller-type limits; target defs a single one.
        if d.axis == "caller":
            parts = []
            if d.user_max_requests is not None:
                parts.append(f"user {d.user_max_requests}")
            if d.agent_max_requests is not None:
                parts.append(f"agent {d.agent_max_requests}")
            limit_str = ", ".join(parts)
        else:
            limit_str = f"{d.max_requests} req"
        summary = f"{limit_str} / {d.window_seconds}s ({state})"
        if d.fail_closed:
            summary += ", fail-closed"
        fields.append(
            {
                "key": d.build_id(),
                "label": d.build_id(),
                "value": summary,
                "raw_value": None,  # read-only; not copyable as a config value
                "is_masked": False,
                "unit": None,
            }
        )

    return {
        "id": "rate_limit_definitions",
        "title": "Rate Limit Definitions (read-only)",
        "order": 999,
        "fields": fields,
    }


# ---------------------------------------------------------------------------
# Existing endpoint (unchanged)
# ---------------------------------------------------------------------------


def _humanize(name: str) -> str:
    """Turn a custom-type slug (e.g. "n8n_workflow") into a display label."""
    return name.replace("-", " ").replace("_", " ").title()


async def _custom_type_tabs() -> list[dict[str, str]]:
    """Lightweight tab list ({name, display_name}) for enabled custom types.

    Sourced from the shared in-process descriptor cache (zero Mongo reads).
    Returns an empty list if the feature is disabled or the lookup fails so
    the hot config path stays resilient.
    """
    if not settings.custom_entity_types_enabled:
        return []
    try:
        from ..repositories.factory import get_custom_entity_service

        descriptors = await get_custom_entity_service().list_types()
        return [
            {"name": d.name, "display_name": d.display_name or _humanize(d.name)}
            for d in descriptors
        ]
    except Exception:
        logger.exception("Failed to load custom-type tabs for /api/config")
        return []


@router.get(
    "",
    summary="Get registry configuration",
    description="Returns the current deployment mode, registry mode, and enabled features",
)
async def get_config(
    user_context: Annotated[dict, Depends(enhanced_auth)],
) -> dict[str, Any]:
    """Get current registry configuration.

    Requires authentication. This endpoint exposes deployment topology, enabled
    feature flags, the active auth provider, and other internal configuration
    that aids reconnaissance, so it is gated behind an authenticated session and
    fails closed (401) for anonymous callers. Pre-login UI needs (application
    title, available OAuth providers) are served by the dedicated unauthenticated
    ``/api/version`` and ``/api/auth/*`` endpoints instead.
    """
    del user_context  # Presence enforces authentication; contents unused here.
    # User-group fallback feature flags (issue #1127). These let the frontend
    # decide whether to show the "User Groups" IAM tab and the "Also create in
    # PingFederate" checkbox without baking provider names into the UI.
    auth_provider_lower = (settings.auth_provider or "").lower()
    fallback_providers_lower = [
        p.lower() for p in settings.idp_user_group_fallback_enabled_providers
    ]
    user_group_management_enabled = auth_provider_lower in fallback_providers_lower
    pingfederate_user_management_enabled = (
        user_group_management_enabled and auth_provider_lower == "pingfederate"
    )

    return {
        "deployment_mode": settings.deployment_mode.value,
        "registry_mode": settings.registry_mode.value,
        "auth_provider": settings.auth_provider,
        "idp_user_group_fallback_enabled_providers": list(
            settings.idp_user_group_fallback_enabled_providers
        ),
        "user_group_management_enabled": user_group_management_enabled,
        "pingfederate_user_management_enabled": pingfederate_user_management_enabled,
        "nginx_updates_enabled": settings.nginx_updates_enabled,
        "registration_gate_enabled": settings.registration_gate_enabled,
        "dedup_registration_hint_enabled": settings.dedup_registration_hint_enabled,
        "asset_lifecycle_statuses": [s.value for s in LifecycleStatus],
        "coding_assistants": settings.coding_assistants_list,
        "ui_title": settings.effective_ui_title,
        "features": {
            "mcp_servers": (
                settings.registry_mode in (RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY)
                and settings.show_servers_tab
            ),
            "agents": (
                settings.registry_mode in (RegistryMode.FULL, RegistryMode.AGENTS_ONLY)
                and settings.show_agents_tab
            ),
            "skills": (
                settings.registry_mode in (RegistryMode.FULL, RegistryMode.SKILLS_ONLY)
                and settings.show_skills_tab
            ),
            "virtual_servers": (
                settings.registry_mode in (RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY)
                and settings.show_virtual_servers_tab
            ),
            "federation": settings.registry_mode == RegistryMode.FULL,
            "gateway_proxy": settings.deployment_mode == DeploymentMode.WITH_GATEWAY,
            "custom_types": settings.custom_entity_types_enabled,
            "openapi_servers": settings.openapi_mcp_enabled,
        },
        "custom_types": await _custom_type_tabs(),
    }


# ---------------------------------------------------------------------------
# Export format enum and export helpers
# ---------------------------------------------------------------------------


class ExportFormat(str, Enum):
    """Supported configuration export formats."""

    ENV = "env"
    JSON = "json"
    TFVARS = "tfvars"
    YAML = "yaml"


def _iter_group_fields(
    group_def: dict[str, Any],
) -> list[tuple[str, str, bool, str | None]]:
    """Yield (field_name, display_name, is_sensitive, subgroup_title) for all fields in a group.

    For groups without subgroups, subgroup_title is None.
    For groups with subgroups, top-level fields come first, then subgroup fields.
    """
    results: list[tuple[str, str, bool, str | None]] = []
    for field_name, display_name, is_sensitive in group_def["fields"]:
        results.append((field_name, display_name, is_sensitive, None))
    for sg in group_def.get("subgroups", []):
        for field_name, display_name, is_sensitive in sg["fields"]:
            results.append((field_name, display_name, is_sensitive, sg["title"]))
    return results


def _export_as_env(include_sensitive: bool = False) -> str:
    """Export configuration as .env file format.

    Uppercased keys, group header comments, commented-out sensitive fields
    when include_sensitive is False, lowercase booleans, commented-out None values.
    """
    lines = [
        "# MCP Gateway Registry Configuration",
        f"# Exported: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "# WARNING: Sensitive values are masked unless explicitly included",
        "",
    ]

    for group_id, group_def in sorted(CONFIG_GROUPS.items(), key=lambda x: x[1]["order"]):
        lines.append(f"# === {group_def['title']} ===")
        current_sg = None
        for field_name, _display_name, is_sensitive, sg_title in _iter_group_fields(group_def):
            if sg_title and sg_title != current_sg:
                lines.append(f"# --- {sg_title} ---")
                current_sg = sg_title
            value = _get_field_value(field_name)
            env_key = field_name.upper()
            sensitive = is_sensitive or _is_sensitive_field(field_name)

            if sensitive:
                if include_sensitive:
                    lines.append(f"{env_key}={value}")
                else:
                    lines.append(f"# {env_key}=<SENSITIVE_VALUE_MASKED>")
            elif value is None:
                lines.append(f"# {env_key}=")
            elif isinstance(value, bool):
                lines.append(f"{env_key}={str(value).lower()}")
            else:
                lines.append(f"{env_key}={value}")
        lines.append("")

    return "\n".join(lines)


def _export_as_json(include_sensitive: bool = False) -> str:
    """Export configuration as JSON with _metadata and configuration sections.

    Uses json.dumps with default=str for non-serialisable types.
    """
    config: dict[str, dict[str, Any]] = {}
    for group_id, group_def in CONFIG_GROUPS.items():
        group_config: dict[str, Any] = {}
        for field_name, _display_name, is_sensitive, _sg_title in _iter_group_fields(group_def):
            value = _get_field_value(field_name)
            sensitive = is_sensitive or _is_sensitive_field(field_name)

            if sensitive and not include_sensitive:
                group_config[field_name] = "<MASKED>"
            else:
                group_config[field_name] = value
        config[group_id] = group_config

    return json.dumps(
        {
            "_metadata": {
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "registry_mode": settings.registry_mode.value,
                "includes_sensitive": include_sensitive,
            },
            "configuration": config,
        },
        indent=2,
        default=str,
    )


def _export_as_tfvars(include_sensitive: bool = False) -> str:
    """Export configuration as Terraform .tfvars format.

    Lowercase keys, quoted strings, unquoted booleans/numbers,
    commented-out sensitive/None values.
    """
    lines = [
        "# MCP Gateway Registry - Terraform Variables",
        f"# Exported: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
    ]

    for group_id, group_def in sorted(CONFIG_GROUPS.items(), key=lambda x: x[1]["order"]):
        lines.append(f"# {group_def['title']}")
        current_sg = None
        for field_name, _display_name, is_sensitive, sg_title in _iter_group_fields(group_def):
            if sg_title and sg_title != current_sg:
                lines.append(f"# {sg_title}")
                current_sg = sg_title
            value = _get_field_value(field_name)
            tf_key = field_name.lower()
            sensitive = is_sensitive or _is_sensitive_field(field_name)

            if sensitive:
                if include_sensitive:
                    if isinstance(value, str):
                        lines.append(f'{tf_key} = "{value}"')
                    else:
                        lines.append(f"{tf_key} = {value}")
                else:
                    lines.append(f'# {tf_key} = "<SENSITIVE>"')
            elif value is None:
                lines.append(f"# {tf_key} = null")
            elif isinstance(value, bool):
                lines.append(f"{tf_key} = {str(value).lower()}")
            elif isinstance(value, int | float):
                lines.append(f"{tf_key} = {value}")
            elif isinstance(value, str):
                lines.append(f'{tf_key} = "{value}"')
            else:
                lines.append(f'{tf_key} = "{value}"')
        lines.append("")

    return "\n".join(lines)


def _export_as_yaml(include_sensitive: bool = False) -> str:
    """Export configuration as YAML with metadata and configuration sections.

    Lowercase booleans, multi-line string handling with block scalar (|).
    """
    lines = [
        "# MCP Gateway Registry Configuration",
        f"# Exported: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        "metadata:",
        f"  exported_at: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"  registry_mode: {settings.registry_mode.value}",
        f"  includes_sensitive: {str(include_sensitive).lower()}",
        "",
        "configuration:",
    ]

    for group_id, group_def in sorted(CONFIG_GROUPS.items(), key=lambda x: x[1]["order"]):
        lines.append(f"  # {group_def['title']}")
        lines.append(f"  {group_id}:")
        current_sg = None
        for field_name, _display_name, is_sensitive, sg_title in _iter_group_fields(group_def):
            if sg_title and sg_title != current_sg:
                lines.append(f"    # {sg_title}")
                current_sg = sg_title
            value = _get_field_value(field_name)
            sensitive = is_sensitive or _is_sensitive_field(field_name)

            if sensitive:
                if include_sensitive:
                    if isinstance(value, str):
                        lines.append(f'    {field_name}: "{value}"')
                    else:
                        lines.append(f"    {field_name}: {value}")
                else:
                    lines.append(f'    {field_name}: "<MASKED>"')
            elif value is None:
                lines.append(f"    {field_name}: null")
            elif isinstance(value, bool):
                lines.append(f"    {field_name}: {str(value).lower()}")
            elif isinstance(value, str):
                if "\n" in value:
                    lines.append(f"    {field_name}: |")
                    for line in value.split("\n"):
                        lines.append(f"      {line}")
                else:
                    lines.append(f'    {field_name}: "{value}"')
            else:
                lines.append(f"    {field_name}: {value}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# GET /api/config/export — admin-only configuration export
# ---------------------------------------------------------------------------

_EXPORT_CONTENT_TYPES = {
    ExportFormat.ENV: "text/plain",
    ExportFormat.JSON: "application/json",
    ExportFormat.TFVARS: "text/plain",
    ExportFormat.YAML: "application/x-yaml",
}

_EXPORT_FILENAMES = {
    ExportFormat.ENV: "mcp-registry.env",
    ExportFormat.JSON: "mcp-registry-config.json",
    ExportFormat.TFVARS: "mcp-registry.tfvars",
    ExportFormat.YAML: "mcp-registry-config.yaml",
}

_EXPORT_FUNCTIONS = {
    ExportFormat.ENV: _export_as_env,
    ExportFormat.JSON: _export_as_json,
    ExportFormat.TFVARS: _export_as_tfvars,
    ExportFormat.YAML: _export_as_yaml,
}


@router.get(
    "/export",
    summary="Export registry configuration",
    description="Export configuration in various formats. Admin only.",
)
async def export_config(
    request: Request,
    user_context: Annotated[dict, Depends(enhanced_auth)],
    format: ExportFormat = Query(
        ExportFormat.ENV,
        description="Export format: env, json, tfvars, yaml",
    ),
    include_sensitive: bool = Query(
        False,
        description=(
            "Include sensitive values in the export. Denied by default. When "
            "true you MUST also pass confirm_sensitive_export=true to "
            "acknowledge that every configured secret will be written to the "
            "response in cleartext."
        ),
    ),
    confirm_sensitive_export: bool = Query(
        False,
        description=(
            "Explicit acknowledgement required alongside include_sensitive=true "
            "to bulk-export secrets. Without it, sensitive values are masked."
        ),
    ),
) -> PlainTextResponse:
    """Export configuration in the specified format.

    Sensitive values are masked unless the caller explicitly opts in with BOTH
    include_sensitive=true AND confirm_sensitive_export=true. This deny-by-
    default posture prevents a single admin request from silently dumping every
    secret in the deployment; the second flag forces an explicit acknowledgement
    of the blast radius. On any ambiguity the export fails closed (masked).
    """
    if not user_context.get("is_admin", False):
        raise HTTPException(
            status_code=403,
            detail="Admin access required to export configuration",
        )

    # Deny-by-default: a sensitive export requires the explicit second
    # acknowledgement. Passing include_sensitive without the confirmation is
    # rejected outright rather than silently downgraded, so a caller who
    # believes they are exporting secrets is told the request was refused.
    if include_sensitive and not confirm_sensitive_export:
        raise HTTPException(
            status_code=400,
            detail=(
                "Exporting sensitive values requires explicit confirmation. "
                "Re-issue the request with both include_sensitive=true and "
                "confirm_sensitive_export=true to acknowledge that all "
                "configured secrets will be returned in cleartext."
            ),
        )

    username = user_context.get("username", "unknown")

    if not _check_rate_limit(username):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
        )

    CONFIG_EXPORT_REQUESTS.labels(
        format=format.value,
        includes_sensitive=str(include_sensitive),
    ).inc()

    # Audit log. Use the trusted-hop client IP resolver rather than the raw
    # (spoofable) forwarded header so the audit trail records a non-forgeable
    # source when behind the reverse proxy.
    client_ip = get_client_ip(request)
    logger.info(
        "Config export requested by user=%s format=%s include_sensitive=%s ip=%s",
        username,
        format.value,
        include_sensitive,
        client_ip,
    )

    audit_logger = getattr(request.app.state, "audit_logger", None)
    if audit_logger:
        try:
            import uuid
            from datetime import datetime

            from ..audit.models import (
                Action,
                Identity,
                RegistryApiAccessRecord,
            )
            from ..audit.models import (
                Request as AuditRequest,
            )
            from ..audit.models import (
                Response as AuditResponse,
            )

            record = RegistryApiAccessRecord(
                timestamp=datetime.now(UTC),
                request_id=str(uuid.uuid4()),
                identity=Identity(
                    # Prefer human-readable email for the audit record.
                    username=user_context.get("email") or username,
                    auth_method=user_context.get("auth_method", "unknown"),
                    is_admin=True,
                    credential_type="session_cookie",
                ),
                request=AuditRequest(
                    method="GET",
                    path="/api/config/export",
                    client_ip=client_ip,
                    query_params={
                        "format": format.value,
                        "include_sensitive": include_sensitive,
                    },
                ),
                response=AuditResponse(status_code=200, duration_ms=0),
                action=Action(
                    operation="read",
                    resource_type="config",
                    description=f"Exported configuration as {format.value}",
                ),
            )
            await audit_logger.log_event(record)
        except Exception:
            logger.debug("Could not write structured audit event for config_export", exc_info=True)

    content = _EXPORT_FUNCTIONS[format](include_sensitive)
    media_type = _EXPORT_CONTENT_TYPES[format]
    filename = _EXPORT_FILENAMES[format]

    return PlainTextResponse(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
