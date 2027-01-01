import ipaddress
import logging
import re
from datetime import UTC
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from registry.common.request_origin import normalize_origin
from registry.common.secret_key import (
    validate_secret_key,
    validate_signing_secret,
)
from registry.common.session_cookie import (
    DEFAULT_SESSION_COOKIE_NAME,
    check_host_prefix_settings,
    check_session_cookie_name,
    effective_session_cookie_name,
    session_cookie_signing_salt,
)
from registry.constants import (
    MAX_EMBEDDINGS_EXTRA_HEADERS,
    REGISTRY_MANAGED_EMBEDDINGS_HEADERS,
)
from registry.utils.embeddings_provider import (
    resolve_remote_model,
)
from registry.utils.header_validation import (
    validate_header_name,
    validate_header_value,
)


def _normalize_cors_origin(value: str) -> str | None:
    """Validate and normalize a single CORS origin string.

    The parser lives in ``registry/common/request_origin.py`` so the CORS
    allowlist and the auth server's MCP Origin check accept the same origins.

    Args:
        value: Candidate origin string (already whitespace-stripped).

    Returns:
        The normalized ``scheme://host[:port]`` origin (lower-cased scheme and
        host), or ``None`` if the value is not a well-formed exact origin.
    """
    return normalize_origin(value)


# Accepted values for STORAGE_BACKEND. Keep in sync with the Terraform allowlist
# at terraform/aws-ecs/variables.tf (issue #955) so both layers reject the same
# typos with the same messages.
ALLOWED_STORAGE_BACKENDS: frozenset[str] = frozenset(
    {
        "documentdb",
        "mongodb-ce",
        "mongodb",
        "mongodb-atlas",
    }
)


# Loopback origins auto-trusted for CORS only in local development (when the
# container /app directory is absent). Covers the common React/Vite dev-server
# ports on both localhost and 127.0.0.1. These are NEVER added in a container
# deployment; production must configure CORS_ALLOWED_ORIGINS explicitly.
LOCAL_DEV_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8000",
)


# MongoDB-compatible backends. All values in this set route to the same
# DocumentDB/MongoDB repositories via the factory; documentdb is retained
# only to preserve AWS DocumentDB-specific SCRAM-SHA-1 auth selection in
# utils/mongodb_connection.py.
MONGODB_BACKENDS: frozenset[str] = frozenset(
    {
        "documentdb",
        "mongodb-ce",
        "mongodb",
        "mongodb-atlas",
    }
)


# Accepted values for SECRET_STORE_BACKEND (per-user egress credential vault).
# Mirrors the ALLOWED_STORAGE_BACKENDS pattern.
ALLOWED_SECRET_STORES: frozenset[str] = frozenset(
    {
        "secrets-manager",
        "openbao",
    }
)

# Absolute upper bound (hours) on the configurable MCP access-token max TTL.
# mcp_token_max_ttl_hours is clamped to this regardless of operator config.
# These are self-signed bearer tokens with NO revocation path (no introspection
# / denylist; the only kill switch is rotating SECRET_KEY, which invalidates
# every token at once), so an unbounded lifetime is a security risk. 7 days is
# the hard ceiling; longer-lived, revocable credentials should come from an IdP.
# Issue #1477.
MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS: int = 168

# Advisory duplicate-check thresholds, per embeddings model. Cosine scales are
# model-specific and not comparable, so one number cannot serve every model:
# measured against the same corpus, all-MiniLM-L6-v2 puts unrelated pairs at
# 0.00-0.25 and genuine duplicates at 0.50-0.83, while
# openai/text-embedding-ada-002 puts unrelated pairs at 0.73-0.78 (gibberish
# still scores 0.736) and genuine duplicates at 0.83-0.92. Running MiniLM's
# number on ada-002 sits below its noise floor and advises
# dedup_max_suggestions unrelated entries on every registration, which is the
# symptom issue #1696 reported.
#
# Keys are matched as case-insensitive substrings of EMBEDDINGS_MODEL_NAME, so
# a provider prefix ('openai/text-embedding-ada-002') still resolves.
# DEDUP_SCORE_THRESHOLD overrides all of this when set.
DEDUP_THRESHOLD_BY_EMBEDDINGS_MODEL: dict[str, float] = {
    "all-minilm-l6-v2": 0.45,
    "text-embedding-ada-002": 0.85,
}

# Used when no threshold is configured and the model is not one we have
# measured. Deliberately mid-scale: an uncalibrated model can place unrelated
# pairs anywhere, and a too-low guess is the noisy failure, not the quiet one.
DEDUP_THRESHOLD_UNKNOWN_MODEL_DEFAULT: float = 0.6

# Upgrade guide named in the Keycloak registration startup banner.
KEYCLOAK_UPGRADE_GUIDE: str = "docs/upgrade-to-1.40.0.md"


class DeploymentMode(str, Enum):
    """Deployment mode options."""

    WITH_GATEWAY = "with-gateway"
    REGISTRY_ONLY = "registry-only"


class RegistryMode(str, Enum):
    """Registry operating modes."""

    FULL = "full"
    SKILLS_ONLY = "skills-only"
    MCP_SERVERS_ONLY = "mcp-servers-only"
    AGENTS_ONLY = "agents-only"


class InternalDeploymentType(str, Enum):
    """Classification of an internal/workshop deployment (telemetry label only)."""

    NONE = "none"
    DEV = "dev"
    WORKSHOP = "workshop"
    OTHER = "other"


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",  # Ignore extra environment variables
    )

    # Network binding: default "0.0.0.0" binds to all IPv4 interfaces inside
    # the container (works everywhere). Opt into IPv6 dual-stack by setting
    # BIND_HOST=:: — but note that requires net.ipv6.bindv6only=0 on the host
    # AND an IPv6 loopback in the container image, which the stock Docker
    # image does not have. See docs/TELEMETRY.md and
    # docs/unified-parameter-reference.md (Group 4) for details.
    bind_host: str = "0.0.0.0"  # nosec B104 - bind to all IPv4 interfaces inside container

    # Frontend Real User Monitoring (RUM) hook
    rum_snippet_b64: str = Field(
        default="",
        description="Base64-encoded HTML snippet injected as /rum.js for Real User Monitoring (RUM). Empty disables RUM (default). May contain a vendor access token, so treat as sensitive.",
    )
    rum_allowed_hosts: str = Field(
        default="",
        description="Comma-separated allowlist of hosts the RUM snippet may reference (script src and beacon endpoints). If set, the snippet is rejected (fail closed) when it references any host not on the list. Empty disables the check.",
    )

    # Runtime UI branding folder (logos, favicon, manifest.json, theme.css)
    ui_branding_dir: str | None = Field(
        default=None,
        description="Directory holding the UI branding files served at {ROOT_PATH}/branding/<name>. Flat folder, no subdirectories. When unset, resolves to /app/branding in the container and ./branding in local dev. The entrypoint extracts UI_BRANDING_ARCHIVE_B64 into this directory when that variable is set.",
    )

    # Auth settings
    secret_key: str = ""
    # Read by both services (the auth server shares this class). The configured
    # SESSION_COOKIE_NAME; every reader and writer of the cookie uses
    # session_cookie_effective_name, which adds the __Host- prefix when it is on.
    # Validated in __init__ so both services refuse a name a browser would not keep.
    session_cookie_name: str = DEFAULT_SESSION_COOKIE_NAME
    session_max_age_seconds: int = Field(
        default=60 * 60 * 8,
        description=(
            "Browser session lifetime in seconds, default 8 hours. The auth server "
            "stores the session for this long and gives the session cookie this "
            "Max-Age; the registry and the auth server refuse a cookie signed longer "
            "ago. Set the same value on both services. Must be positive."
        ),
    )
    # Secure-by-default: on an HTTPS request the session cookie carries the
    # Secure flag exactly when this is true. On plain HTTP it never does (a
    # browser drops a Secure cookie set over HTTP), so a localhost stack needs
    # no opt-out. The auth server's login and the registry's expiries both
    # decide through session_cookie_secure_flag.
    session_cookie_secure: bool = True
    session_cookie_domain: str | None = None  # e.g., ".example.com" for cross-subdomain sharing
    session_cookie_host_prefix: bool = Field(
        default=False,
        description=(
            "Name the session cookie __Host-<SESSION_COOKIE_NAME> and set it Secure, "
            "Path=/ and without Domain, so no sibling subdomain can set or overwrite "
            "it. Requires SESSION_COOKIE_SECURE=true and an empty SESSION_COOKIE_DOMAIN; "
            "startup fails otherwise. Turning it on renames the cookie, which signs "
            "every user out once. Read by the registry and the auth server."
        ),
    )

    # CORS allowlist. Comma-separated list of exact origins (scheme + host +
    # optional port) permitted to make credentialed cross-origin requests to
    # the registry API, e.g. "https://app.example.com,https://admin.example.com".
    # There is deliberately NO wildcard / regex fallback: an unset or empty list
    # means only same-origin requests are accepted (fail closed). In local dev
    # (no /app dir) the loopback origins are auto-added so the React dev server
    # keeps working; production must set this explicitly.
    cors_allowed_origins: str = Field(
        default="",
        description=(
            "Comma-separated exact origins allowed to make credentialed "
            "cross-origin requests (e.g. https://app.example.com). Empty means "
            "same-origin only; there is no wildcard fallback. Loopback origins "
            "are auto-added in local dev."
        ),
    )
    auth_server_url: str = "http://localhost:8888"
    auth_server_external_url: str = "http://localhost:8888"  # External URL for OAuth redirects
    trusted_external_hosts: str = Field(
        default="",
        description=(
            "Comma-separated hostnames (optionally host:port) that are trusted "
            "to appear in the inbound Host header when building external URLs "
            "for OAuth redirects. Empty means derive the allowlist from "
            "registry_url (and loopback in local dev). A Host header not on this "
            "allowlist is rejected: the external URL falls back to the "
            "configured registry_url host instead of reflecting the attacker-"
            "supplied Host (fail closed). Set this when the deployment is "
            "reached at additional hostnames (e.g. a vanity domain)."
        ),
    )
    auth_provider: str = "cognito"  # cognito, keycloak, entra, okta, auth0, pingfederate, oidc
    registry_static_token_auth_enabled: bool = False  # Enable static token auth (IdP-independent)
    registry_api_token: str = ""  # Static API token for registry access
    registry_api_keys: str = ""  # Multi-key static tokens JSON (Issue #779)
    max_tokens_per_user_per_hour: int = 100  # JWT token vending rate limit
    # MCP access-token (self-signed gateway JWT) lifetime, in hours. The Generate
    # Token page / POST /api/tokens/generate mints these; `default` is used when a
    # caller omits expires_in_hours, and a requested value is clamped to `max`.
    # `max` is itself bounded by MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS (168h / 7 days):
    # these are self-signed bearer tokens with no revocation path, so an unbounded
    # lifetime is a security risk. See _clamp_token_max_ttl_hours. Issue #1477.
    mcp_token_default_ttl_hours: int = 8
    mcp_token_max_ttl_hours: int = 24
    ide_oauth_client_id: str = Field(
        default="",
        description=(
            "Pre-registered public OAuth client_id that IDEs (e.g. Cursor) use to "
            "initiate the gateway login flow. When set, the server's Connect config "
            "advertises this client_id and omits the static gateway token, so the IDE "
            "shows a login button and runs the OAuth/PKCE flow. Use this when anonymous "
            "Dynamic Client Registration is disabled on the auth provider and a fixed "
            "public client is registered instead. Empty (default) keeps the legacy "
            "static-token Connect config."
        ),
    )
    ide_oauth_callback_port: int = Field(
        default=0,
        description=(
            "Fixed loopback callback port the IDE should use for the OAuth login "
            "redirect (http://localhost:<port>/callback). Needed for IdPs that match "
            "the redirect_uri literally including the port (Okta, Entra, Cognito): the "
            "operator registers http://localhost:<port>/callback on the public client, "
            "and the Connect dialog emits the matching --callback-port so the IDE does "
            "not pick a random port. 0 (default) omits it, which is correct for Keycloak "
            "(wildcard loopback redirect) and DCR flows. Only used when "
            "ide_oauth_client_id (or a per-server oauth_client_id) is set."
        ),
        ge=0,
        le=65535,
    )
    ide_connect_scope: str = Field(
        default="",
        description=(
            "Optional scope for the Claude Code Connect snippet. When set, the "
            "generated `claude mcp add` command emits `--scope <value>` (e.g. "
            "`user` to install the server for every project instead of only the "
            "current directory, or `project` to share it via .mcp.json). Empty "
            "(default) omits the flag entirely, preserving Claude Code's own "
            "default (`local`) and the historical snippet. Only affects the "
            "displayed Claude Code snippet — no effect on Cursor/Codex configs "
            "or on gateway behaviour."
        ),
    )

    # Registration webhook settings (Issue #742)
    registration_webhook_url: str | None = Field(
        default=None,
        description="Webhook URL to POST to on successful registration or deletion. Disabled if not set.",
    )
    registration_webhook_auth_header: str = Field(
        default="Authorization",
        description="Auth header name for webhook requests (e.g., Authorization, X-API-Key)",
    )
    registration_webhook_auth_token: str | None = Field(
        default=None,
        description="Auth token for webhook. If header is Authorization, Bearer is auto-prepended.",
    )
    registration_webhook_timeout_seconds: int = Field(
        default=10,
        description="Timeout for webhook HTTP calls in seconds",
    )
    registration_webhook_signing_secret: str | None = Field(
        default=None,
        description=(
            "Shared secret for HMAC-SHA256 signing of outbound registration "
            "webhook payloads. When set, an X-Registry-Signature header is added. "
            "When unset, no signature is sent (current behavior)."
        ),
    )

    # Lifecycle workflow settings (Issue #1330)
    registration_enforced_status: str | None = Field(
        default=None,
        description=(
            "When set (e.g. 'draft'), mandates the initial lifecycle status for all "
            "new asset registrations. A registration with no status is forced to this "
            "value; a registration with a different explicit status fails with 4xx. "
            "Unset = current behavior (new assets default to 'active')."
        ),
    )

    # SKILL.md frontmatter validation on skill register and update
    skill_frontmatter_validation_enabled: bool = Field(
        default=False,
        description=(
            "Reject a skill registration, or an update that changes the SKILL.md URL, "
            "with 400 when the SKILL.md frontmatter name differs from its folder or "
            "from the registry name, the description is empty, or the MCP Skills "
            "extension could not list the frontmatter. OFF by default: the skill "
            "registers and the extension skips it, with the reason in its MCP status. "
            "The frontmatter version fill applies either way."
        ),
    )

    # Accept new skill content at an unchanged URL (#2200)
    skill_update_refetch_enabled: bool = Field(
        default=True,
        description=(
            "Allow a skill update with accept_new_content: true to fetch SKILL.md and "
            "its companion files again at an unchanged URL, record them as the new "
            "integrity baseline and clear content drift. This is how an owner accepts "
            "a change pushed to a branch URL. The content is withheld until a security "
            "scan of those exact bytes passes. When false, such a request returns 400."
        ),
    )

    # Caller-supplied asset id (Issue #1276)
    allow_caller_supplied_asset_id: bool = Field(
        default=False,
        description=(
            "Allow callers to supply their own asset 'id' on the public "
            "server/agent/skill registration routes. Fail-closed: OFF by default, "
            "so a supplied id is rejected (422) and ids auto-generate as before. "
            "When true, a supplied id must pass the safe-charset validation and be "
            "unique. Federation sync is NOT affected by this flag (peer ids are "
            "governed by the peer allowlist)."
        ),
    )

    # Registration Gate Configuration (Admission Control, Issue #809)
    registration_gate_enabled: bool = Field(
        default=False,
        description="Enable registration gate (admission control webhook) for all asset registrations and updates",
    )
    registration_gate_url: str = Field(
        default="",
        description="URL of the registration gate endpoint (HTTPS recommended, HTTP triggers warning)",
    )
    registration_gate_auth_type: str = Field(
        default="none",
        description="Auth type for gate endpoint: 'none', 'api_key', 'bearer', or 'oauth2_client_credentials'",
    )
    registration_gate_auth_credential: str = Field(
        default="",
        description="API key or Bearer token for authenticating with the gate endpoint",
    )
    registration_gate_auth_header_name: str = Field(
        default="X-Api-Key",
        description="HTTP header name for API key auth (only used when auth_type='api_key')",
    )
    registration_gate_timeout_seconds: int = Field(
        default=5,
        description="HTTP request timeout in seconds for each gate call attempt",
    )
    registration_gate_max_retries: int = Field(
        default=2,
        description="Maximum retry attempts for gate calls on transient failures",
    )

    # Registration Gate OAuth2 Client Credentials (Issue #917)
    registration_gate_oauth2_token_url: str = Field(
        default="",
        description="OAuth2 token endpoint URL for client credentials flow",
    )
    registration_gate_oauth2_client_id: str = Field(
        default="",
        description="OAuth2 client ID for client credentials flow",
    )
    registration_gate_oauth2_client_secret: str = Field(
        default="",
        description="OAuth2 client secret for client credentials flow",
    )
    registration_gate_oauth2_scope: str = Field(
        default="",
        description="OAuth2 scope parameter (e.g., api://app-id/.default for Entra)",
    )

    # Embeddings settings [Default]
    embeddings_provider: str = "sentence-transformers"  # 'sentence-transformers' or 'litellm'
    embeddings_model_name: str = "all-MiniLM-L6-v2"
    embeddings_model_dimensions: int = 384  # 384 for default and 1024 for bedrock titan v2

    # HNSW vector search tuning (only used with the DocumentDB backend; MongoDB
    # CE and Atlas take the client-side path, where these are inert).
    #
    # efSearch is the dynamic candidate queue HNSW keeps during traversal, the
    # equivalent of numCandidates in MongoDB Atlas. It bounds how many documents
    # the search can return, so k can never usefully exceed it. DocumentDB caps
    # it at 1000. Raised from 100 to 1000 in issue #1751: the search runs a
    # single global query now rather than one per entity type, so the whole
    # traversal budget goes to that one query.
    # Capped at 1000 so a typo fails at startup rather than on every query:
    # DocumentDB rejects a larger value at query time.
    vector_search_ef_search: int = Field(default=1000, ge=1, le=1000)

    # DocumentDB applies $match AFTER the vector search, so k is spent selecting
    # nearest neighbours before entity_type and status/enabled filtering runs,
    # and whatever the filters discard is simply lost. Over-request to
    # compensate; MongoDB Atlas calls this the overrequest pattern and
    # recommends at least 20x. k = max_results * this, clamped to half of
    # efSearch (issue #1751).
    #
    # Must be at least 1. A zero or negative multiplier would build a pipeline
    # asking for no candidates.
    vector_search_overrequest: int = Field(default=20, ge=1, le=1000)

    # Concurrent model.encode() calls allowed process-wide. encode() runs in a
    # worker thread so it no longer blocks the event loop, but torch also
    # parallelises inside a single encode, so unbounded threads would make every
    # concurrent search slower. Small on purpose (issue #1751).
    embeddings_encode_concurrency: int = Field(default=2, ge=1, le=64)

    # Search fusion method: 'rrf' (Reciprocal Rank Fusion, industry standard)
    # or 'legacy' (previous additive formula). RRF avoids score saturation and
    # handles missing embeddings gracefully.
    search_fusion_method: str = "rrf"

    # Exact matches for hyphenated and dotted query terms rank first (issue #2184).
    search_exact_term_first_enabled: bool = Field(
        default=True,
        description=(
            "List results whose name, path, tags or metadata contain a hyphenated or "
            "dotted query term (for example ABCASD-S1) as a whole word before other "
            "results. Set false to restore the previous ranking exactly, without an "
            "image rollback."
        ),
    )

    # Debug aid: log the raw user search query. Off by default because a query is
    # free text a user typed and can contain PII. Turning it on logs the query at
    # INFO in both the registry and mcpgw, and each logs a startup warning so it
    # is not left on unnoticed. See docs/SECURITY_GUIDELINES.md.
    search_log_query_text: bool = False

    # Custom entity types (admin-defined schema-driven catalog types)
    custom_entity_types_enabled: bool = Field(
        default=False,
        description=(
            "Enable admin-defined custom catalog entity types. This is a "
            "feature-invisible kill-switch, not a pause-new-usage flag: when "
            "false the CRUD routers are unregistered (404), the tabs/config "
            "list is empty, and custom types are excluded from both the search "
            "scope and result processing. Existing records remain in the DB but "
            "are unreachable until the flag is re-enabled."
        ),
    )
    custom_type_cache_ttl_seconds: float = Field(
        default=60.0,
        description="TTL for the in-process custom-type descriptor cache (seconds)",
    )
    max_custom_records_per_type: int = Field(
        default=1000,
        description=(
            "Soft cap on records per custom type (0 = unlimited). Best-effort: "
            "the count-then-create check may overshoot slightly under concurrent "
            "creates; it is not a hard transactional guarantee. Guards against "
            "runaway imports hitting the embedding-collection scaling ceiling."
        ),
    )
    max_custom_types: int = Field(
        default=50,
        description=(
            "Cap on the number of custom entity TYPES an admin can define "
            "(0 = unlimited). Guards against unbounded type creation, each of "
            "which carries its own embedding collection. Enforced at type create."
        ),
    )

    # OpenAPI MCP servers (issue #2022): REST APIs served as MCP servers by the
    # openapi-mcp container. See docs/design/openapi-mcp-servers-design.md.
    openapi_mcp_enabled: bool = Field(
        default=False,
        description=(
            "Serve REST APIs as MCP servers through the openapi-mcp container. "
            "Requires DEPLOYMENT_MODE=with-gateway and a REGISTRY_MODE that includes "
            "MCP servers; otherwise the registry turns it off at startup and logs why."
        ),
    )
    openapi_mcp_internal_url: str = Field(
        default="http://openapi-mcp:9876",
        description=(
            "Internal URL of the openapi-mcp container, used by the registry and nginx. "
            "Its host is reserved in the SSRF guard for OpenAPI MCP servers only."
        ),
    )
    openapi_mcp_sync_secret: str = Field(
        default="",
        description=(
            "Signs registry-to-container sync tokens. Required when the feature is on. "
            "At least 32 characters, and different from SECRET_KEY."
        ),
    )
    openapi_mcp_max_servers: int = Field(
        default=10, ge=1, le=100, description="Most OpenAPI MCP servers a deployment can have."
    )
    openapi_mcp_max_targets_per_server: int = Field(
        default=10, ge=1, le=50, description="Most REST targets on one OpenAPI MCP server."
    )
    openapi_mcp_max_tools_per_target: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Most tools one target may produce after its include filters.",
    )
    openapi_mcp_spec_max_bytes: int = Field(
        default=5_242_880,
        ge=1024,
        le=20_971_520,
        description="Largest OpenAPI spec the registry will fetch, in bytes.",
    )
    openapi_mcp_reconcile_interval_seconds: int = Field(
        default=60,
        ge=10,
        le=3600,
        description="Seconds between full reconcile passes against the container.",
    )

    # LiteLLM-specific settings (only used when embeddings_provider='litellm')
    # For Bedrock: Set to None and configure AWS credentials via standard methods
    # (IAM roles, AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY env vars, or ~/.aws/credentials)
    embeddings_api_key: str | None = None
    embeddings_secret_key: str | None = None
    embeddings_api_base: str | None = None
    embeddings_aws_region: str | None = "us-east-1"

    # Response shape of the litellm embeddings endpoint.
    #   "openai"    -> standard {"data": [{"embedding": [...]}]} envelope (default).
    #   "raw_array" -> endpoint returns a bare array of vectors ([[...], [...]]);
    #                  litellm cannot parse that, so the registry calls the endpoint
    #                  directly and extracts the vectors itself. Opt-in only.
    embeddings_response_format: str = "openai"  # "openai" | "raw_array"

    # Timeout and retries for every remote embeddings call (issue #1826). Before
    # LiteLLM was removed these were LiteLLM's own defaults; now they are ours.
    # Retries cover 429, 5xx and connection errors; on Amazon Bedrock they map to
    # botocore's standard retry mode (max_attempts = retries + 1).
    embeddings_request_timeout_seconds: int = Field(default=30, ge=1, le=600)
    embeddings_max_retries: int = Field(default=2, ge=0, le=10)

    # Trim target for the single retry after a failed embedding call (#1917). The
    # first attempt always sends the full text. Only when it fails and the text is
    # longer than this does the registry retry once with the text trimmed: every
    # tool/skill name kept, the longest descriptions shortened first. Unset uses a
    # per-model default: 2048 for Cohere on Amazon Bedrock (its hard limit), 28000
    # otherwise. Lower it for a model with a smaller input limit.
    embeddings_retry_max_input_chars: int | None = Field(default=None, ge=256, le=200000)

    @field_validator("embeddings_retry_max_input_chars", mode="before")
    @classmethod
    def _empty_retry_max_input_chars_is_unset(cls, v: object) -> object:
        """Treat a blank value as unset rather than as a parse error.

        Compose passes ``${EMBEDDINGS_RETRY_MAX_INPUT_CHARS:-}`` and Terraform
        passes an empty string for null, so "not configured" arrives as "".
        Without this the registry refuses to start on those surfaces.
        """
        if isinstance(v, str) and not v.strip():
            return None
        return v

    # Operator-configured extra headers for the embeddings endpoint (issue #1819).
    # Five separate scalar slots rather than one structured value, so every config
    # serializer and every deployment surface keeps treating these as plain
    # strings. Each slot holds one header in HTTP syntax: "Name: value".
    # Only sent when embeddings_provider='litellm'; validated in __init__.
    #
    # NOT a credential store: values are plain config, never encrypted, never
    # masked. A bearer token belongs in EMBEDDINGS_API_KEY or the IdP auth mode.
    embeddings_extra_header_1: str = ""
    embeddings_extra_header_2: str = ""
    embeddings_extra_header_3: str = ""
    embeddings_extra_header_4: str = ""
    embeddings_extra_header_5: str = ""

    # IdP client-credentials auth for the litellm embeddings provider.
    # When embeddings_auth_mode == "idp", a bearer token is fetched from the IdP
    # per token-lifetime and injected on each embedding call instead of a static key.
    # Works with any OAuth2-compliant IdP (Keycloak, Entra, Okta, Auth0, PingFederate).
    embeddings_auth_mode: str | None = None  # None | "static" | "idp"
    embeddings_idp_token_endpoint: str | None = None
    embeddings_idp_client_id: str | None = None
    embeddings_idp_client_secret: str | None = None
    embeddings_idp_scope: str | None = None
    embeddings_idp_timeout_seconds: int = 30
    embeddings_idp_allow_insecure: bool = False  # Local dev only: allow http:// token endpoint

    # Health check settings
    health_check_interval_seconds: int = (
        300  # 5 minutes for automatic background checks (configurable via env var)
    )
    health_check_timeout_seconds: int = 2  # Very fast timeout for user-driven actions

    # Tool list refresh (issue #2050)
    tool_refresh_enabled: bool = Field(
        default=False,
        description=(
            "Fetch tools from servers that stay healthy, on a schedule, so the "
            "stored tool list picks up description and schema changes. Off by "
            "default because each refresh opens an MCP session to the upstream "
            "server. Each registry replica refreshes on its own."
        ),
    )
    tool_refresh_every_cycles: int = Field(
        default=3,
        ge=1,
        le=1000,
        description=(
            "Fetch each healthy server once every this many health cycles. Each "
            "server starts on a random cycle so fetches spread evenly. The period "
            "is at least this value times health_check_interval_seconds."
        ),
    )
    # Tool access listing (issue #2102)
    tool_access_owner_view: Literal["none", "owned"] = Field(
        default="none",
        description=(
            "What a server owner who is not an admin sees on the Tool access page "
            "and GET /api/tool-access. 'none' (the default): nothing, so only "
            "admins and read-only admins see which groups can use each tool. "
            "'owned': the tools on the servers and virtual servers they "
            "registered. Admins and view_all holders always see every tool."
        ),
    )

    @field_validator("tool_access_owner_view", mode="before")
    @classmethod
    def _normalize_tool_access_owner_view(cls, v: object) -> object:
        """Read a blank value as the default and accept any letter case.

        Compose and Terraform pass an unset value as an empty string.
        """
        if isinstance(v, str):
            cleaned = v.strip().lower()
            return cleaned or "none"
        return v

    # How records created before owner account ids were recorded are matched
    # to their owners.
    ownership_id_match_mode: Literal["legacy", "warn", "strict"] = Field(
        default="warn",
        description=(
            "How records and ratings without an owner id are matched to their "
            "owners. 'legacy': by owner name, with no log. 'warn' (the default): "
            "by owner name, and each match is logged and counted. 'strict': "
            "only admins can change them, and only admins and read-only admins see "
            "the private ones, until an admin sets an owner id. Records with an owner "
            "id are compared by id in every mode. Any other value, an empty one "
            "included, stops the registry at startup. The default becomes "
            "'strict' no earlier than 1.43.0."
        ),
    )

    @field_validator("ownership_id_match_mode", mode="before")
    @classmethod
    def _normalize_ownership_id_match_mode(
        cls,
        value: object,
    ) -> object:
        """Trim and lowercase, so ' Strict ' is accepted and 'stric' is not.

        An empty value is not replaced with the default: it fails validation,
        so a deployment that meant to set the mode and left it blank does not
        start with a mode it did not choose.
        """
        if isinstance(value, str):
            return value.strip().lower()
        return value

    tool_fetch_max_concurrency: int = Field(
        default=5,
        ge=1,
        le=100,
        description=(
            "Most background tool fetches one registry process runs at once. "
            "Applies to first checks, recoveries, refreshes and the UI refresh."
        ),
    )

    # WebSocket performance settings
    max_websocket_connections: int = 100  # Reasonable limit for development/testing
    websocket_send_timeout_seconds: float = 2.0  # Allow slightly more time per connection
    websocket_broadcast_interval_ms: int = 10  # Very responsive - 10ms minimum between broadcasts
    websocket_max_batch_size: int = 20  # Smaller batches for faster updates
    websocket_cache_ttl_seconds: int = 1  # 1 second cache for near real-time user feedback

    # Well-known discovery settings
    enable_wellknown_discovery: bool = True
    wellknown_cache_ttl: int = 300  # 5 minutes

    # CIMD (Client ID Metadata Document) publisher (issue #992). Default OFF.
    # When enabled, GET /oauth/client-metadata.json returns a public document
    # describing THIS registry as an OAuth CLIENT; the document's URL is the
    # client_id the registry presents to external CIMD-aware IdPs. Renaming the
    # endpoint would change that client_id, so the path is stable.
    cimd_publisher_enabled: bool = False
    cimd_cache_ttl: int = 3600  # public max-age for the CIMD document
    cimd_client_name: str = "AI Registry Tools"
    cimd_redirect_uris: str = ""  # CSV; default {egress_oauth_callback_base}/oauth2/egress/callback
    cimd_scope: str = ""  # space-separated; default advertised OIDC scopes
    cimd_logo_uri: str = ""  # optional; omitted from the document when empty
    cimd_contacts: str = ""  # CSV operator contact emails; optional

    # ARD Catalog Publisher settings (issue #1294)
    # Publishes /.well-known/ai-catalog.json per the Agentic Resource Discovery spec.
    ard_catalog_enabled: bool = Field(
        default=True,
        description="Enable the /.well-known/ai-catalog.json ARD publisher endpoint",
    )
    ard_registry_enabled: bool = Field(
        default=True,
        description=(
            "Enable the ARD Registry adapter (POST /api/ard/search, GET /api/ard/agents) "
            "and the self application/ai-registry+json catalog entry. Independent of the "
            "Phase 1 publisher toggle ard_catalog_enabled."
        ),
    )
    ard_publisher_domain: str = Field(
        default="",
        description=(
            "FQDN used as the ARD URN publisher (urn:air:<domain>:...). "
            "Empty means derive from the host of registry_url; "
            "falls back to 'example.com' if no resolvable host is available."
        ),
    )
    ard_catalog_default_namespace: str = Field(
        default="",
        description=(
            "Optional override for the URN namespace segment. "
            "Empty uses the entity type (server/agent/skill)."
        ),
    )
    ard_catalog_max_entries_per_type: int = Field(
        default=500,
        description=(
            "Maximum number of entries to load per entity type (servers, agents, "
            "skills) when building the ARD catalog. Caps the DB queries to "
            "prevent unbounded result sets from exhausting memory or starving "
            "connections."
        ),
    )

    # ARD Phase 3 ingestion (issue #1296): all behavior config lives in the DB
    # (FederationConfig.ai_catalog) and is managed via the federation API / External
    # Registries UI, mirroring the Anthropic/ASOR/AWS upstream registries. No
    # per-knob env vars here by design.

    # MCP OAuth discovery settings (RFC 9728 / RFC 8414)
    mcp_https_required: bool = Field(
        default=True,
        description=(
            "Require HTTPS for the canonical MCP resource URL advertised in PRM. "
            "Set to false only in local/dev environments."
        ),
    )
    mcp_resource_documentation_url: str | None = Field(
        default=None,
        description=(
            "Override URL for the `resource_documentation` field in the PRM document. "
            "Defaults to <registry_url>/docs/oauth when unset."
        ),
    )
    mcp_advertised_scopes: str = Field(
        default="",
        description=(
            "Space-separated override for the `scopes_supported` array in the PRM "
            "document. When set, only these scopes are advertised to discovery "
            "clients. Useful when the IdP performs RFC 7591 DCR and rejects "
            "registration requests containing scope names it doesn't recognize. "
            "Example: `openid email profile offline_access`. "
            "When unset, the OIDC-universal set is advertised (see "
            "DEFAULT_ADVERTISED_SCOPES in registry/auth/oauth_metadata.py). The "
            "registry's internal scope names are deliberately NOT advertised: "
            "they are authorization identifiers rather than IdP OAuth scopes, a "
            "scope-validating IdP rejects the authorization request with "
            "`invalid_scope`, and advertising them would name privileged scopes "
            "to a client that may request them via DCR."
        ),
    )
    per_server_prm_all_providers: bool = Field(
        default=False,
        description=(
            "Serve the per-server RFC 9728 PRM "
            "(`/.well-known/oauth-protected-resource/<server>/mcp`) for EVERY "
            "enabled server, on every auth provider and egress mode, and point "
            "that server's 401 `resource_metadata` at it. Clients then send "
            "`resource=<server URL>` to the IdP. Default False keeps the "
            "historical gating (obo_exchange on any provider; everything else "
            "only on Entra). The registry and the auth server both read this "
            "setting: the auth server then also accepts a token whose audience "
            "is that server's URL (path-bound), so sign-in works whether the IdP "
            "honors `resource` or ignores it. Set it on both services. An IdP "
            "that rejects a `resource` value it does not know fails the sign-in."
        ),
    )

    # OpenTelemetry / OTLP settings (metrics-service)
    otel_otlp_endpoint: str | None = None  # OTLP HTTP endpoint (e.g. https://otlp.example.com)
    otel_otlp_export_interval_ms: int = 30000  # OTLP export interval in milliseconds
    otel_exporter_otlp_metrics_temporality_preference: str = "cumulative"  # cumulative or delta

    # OTel-native metric emission migration (issue #1122)
    metrics_legacy_http_post: bool = Field(
        default=False,
        description=(
            "When True, ALSO emit metrics via the legacy HTTP POST path to "
            "metrics-service:8890 in addition to the native OTel path. "
            "For one-release Compose migration only; removed in 1.26.0."
        ),
    )
    otel_metric_export_interval_ms: int = Field(
        default=15000,
        ge=1000,
        description=(
            "OTel SDK metric export push interval in milliseconds. "
            "Default 15s gives near-real-time dashboards during incident "
            "response. Raise to 30000+ for high-traffic production."
        ),
    )

    # Security scanning settings (MCP Servers)
    security_scan_enabled: bool = True
    security_scan_on_registration: bool = True
    security_block_unsafe_servers: bool = True

    # When true, a server failing its scan stays enabled with its HIGH/CRITICAL
    # tools individually blocked instead of the whole server being disabled.
    # Only has effect when security_block_unsafe_servers is true.
    security_allow_unsafe_servers: bool = False

    security_analyzers: str = "yara"  # Comma-separated: yara, llm, or yara,llm
    security_scan_timeout: int = 60  # 1 minute
    security_add_pending_tag: bool = True
    mcp_scanner_llm_api_key: str = ""  # Optional LLM API key for advanced analysis
    security_block_on_scan_failure: bool = Field(
        default=True,
        description=(
            "Treat a scan that could not complete as an unsafe verdict. On by "
            "default, which preserves the behaviour of earlier releases. Turn it "
            "off to leave an asset enabled when its scan raised: such a scan "
            "reports is_safe=False with zero findings, so blocking on it disables "
            "an asset the scanner never actually assessed, and the asset is still "
            "tagged security-pending either way. Deployments with endpoints that "
            "cannot be scanned anonymously (per-user egress OAuth, for instance) "
            "will want it off, since those fail on every registration. Applies to "
            "servers, agents and skills alike; the per-type block_unsafe_* "
            "settings still govern assets the scanner did reach a verdict on."
        ),
    )

    # Agent security scanning settings (A2A Agents)
    agent_security_scan_enabled: bool = True
    agent_security_scan_on_registration: bool = True
    agent_security_block_unsafe_agents: bool = True
    agent_security_analyzers: str = (
        "yara,spec"  # Comma-separated: yara, spec, heuristic, llm, endpoint
    )
    agent_security_scan_timeout: int = 60  # 1 minute
    agent_security_add_pending_tag: bool = True
    a2a_scanner_llm_api_key: str = ""  # Optional Azure OpenAI API key for LLM-based analysis

    # A2A reverse-proxy mode (opt-in)
    a2a_reverse_proxy_enabled: bool = Field(
        default=False,
        description=(
            "Enable A2A agent reverse-proxy generation. When true, each enabled agent "
            "gets nginx location blocks that proxy its A2A traffic (agent card + "
            "JSON-RPC) through the gateway for centralized auth and metrics, instead of "
            "clients connecting directly to the agent backend. When false (default), no "
            "agent proxy blocks are emitted and /agent/* paths fall through to the "
            "existing behavior."
        ),
    )

    # Skill security scanning settings (AI Agent Skills)
    skill_security_scan_enabled: bool = True
    skill_security_scan_on_registration: bool = True
    skill_security_block_unsafe_skills: bool = True
    skill_security_analyzers: str = (
        "static"  # Comma-separated: static, behavioral, llm, meta, virustotal, ai-defense
    )
    skill_security_scan_timeout: int = 120  # 2 minutes
    skill_security_add_pending_tag: bool = True
    skill_scanner_llm_api_key: str = ""  # Optional LLM API key for LLM-based analysis
    skill_scanner_virustotal_api_key: str = ""  # Optional VirusTotal API key
    skill_scanner_ai_defense_api_key: str = ""  # Optional Cisco AI Defense API key

    # GitHub Private Repository Access (SKILL.md fetching)
    github_pat: str = Field(
        default="",
        description="GitHub Personal Access Token for private repo SKILL.md access",
    )
    github_app_id: str = Field(
        default="",
        description="GitHub App ID for installation-based auth",
    )
    github_app_installation_id: str = Field(
        default="",
        description="GitHub App Installation ID",
    )
    github_app_private_key: str = Field(
        default="",
        description="GitHub App private key (PEM format, newlines as \\n)",
    )
    github_extra_hosts: str = Field(
        default="",
        description=(
            "Comma-separated extra GitHub hosts (e.g. github.mycompany.com,raw.github.mycompany.com). "
            "Hosts here receive GitHub auth headers AND bypass the SKILL.md SSRF private-IP check, "
            "so GHES instances on internal networks remain reachable. Keep the list tight."
        ),
    )
    github_api_base_url: str = Field(
        default="https://api.github.com",
        description="GitHub API base URL for App token exchange (for GHES: https://github.mycompany.com/api/v3)",
    )

    # SSRF guard allowlist for server/agent targets that legitimately live on
    # private networks (e.g. self-hosted MCP servers behind Docker service DNS
    # or an internal VPC). The URL guard fails closed by default: any host that
    # resolves to a private/loopback/link-local/metadata address is rejected at
    # registration and refused at fetch time. Operators who proxy to internal
    # backends must explicitly opt those targets in here. The cloud metadata
    # endpoint (169.254.169.254) can never be allowlisted.
    ssrf_allowed_hosts: str = Field(
        default="",
        description=(
            "Comma-separated hostnames (or literal IPs) that may resolve to "
            "private addresses and still be accepted by the SSRF guard for "
            "proxy_pass_url / agent URLs (e.g. 'mcpgw,host.docker.internal,"
            "localhost'). Keep this list tight. The cloud metadata endpoint is "
            "never permitted."
        ),
    )
    ssrf_allowed_cidrs: str = Field(
        default="",
        description=(
            "Comma-separated CIDR ranges whose addresses the SSRF guard accepts "
            "for proxy_pass_url / agent URLs even though they are private (e.g. "
            "'10.0.0.0/8,192.168.0.0/16'). Use for internal MCP-server subnets. "
            "A listed range can also admit reserved IPv4 addresses it contains, such "
            "as Istio's auto-allocated ServiceEntry range '240.240.0.0/16'. "
            "Cloud metadata/credential, link-local, unspecified and multicast "
            "addresses are never permitted."
        ),
    )

    # Trusted-IdP allowlist for the credential-bearing OAuth token endpoints used
    # by per-user egress consent. Deliberately separate from ssrf_allowed_hosts:
    # an operator proxy-target bypass must never relax a token POST, so this is
    # its own opt-in, hosts-only, and defaults to empty (no behaviour change).
    # Needed because a self-hosted IdP (Keycloak, Entra via Private Link, etc.)
    # legitimately resolves to a private address, yet the gateway is already
    # required to trust that same IdP for its own authentication via KEYCLOAK_URL.
    egress_oauth_trusted_idp_hosts: str = Field(
        default="",
        description=(
            "Comma-separated hostnames of operator-controlled OAuth/OIDC identity "
            "providers whose token endpoints may resolve to private addresses "
            "(e.g. 'keycloak.internal.example.com'). Applies ONLY to the "
            "credentialed-OAuth profile used for egress token exchange. Hosts must "
            "be named exactly; no CIDRs and no wildcards. HTTPS is still required, "
            "answers are still resolved, classified and pinned, and cloud/workload "
            "credential, metadata and link-local addresses are never permitted. "
            "Keep this list tight: entries here receive client secrets, refresh "
            "tokens and user assertions."
        ),
    )

    # Forward-proxy egress. OFF by default, deliberately: turning it on relaxes
    # IP-rebind pinning for targets that resolve exclusively to public addresses
    # (a CONNECT tunnel is dialed by name, and the proxy resolves that name
    # itself), so it must be an explicit operator decision rather than a side
    # effect of HTTP_PROXY happening to be exported into the container.
    #
    # NOTE: the SSRF guard reads EGRESS_FORWARD_PROXY_ENABLED from os.environ
    # directly (registry/utils/url_guard.py::_forward_proxy_config), NOT through
    # this field. The guard must stay importable without building Settings,
    # because cli/agentcore uses it with zero registry configuration. This field
    # exists so the value is documented, validated, and visible on the System
    # Config page. tests/unit/utils/test_url_guard_forward_proxy.py asserts the
    # two readers agree on the default and on every truthy spelling Pydantic
    # accepts, because a config page showing 'true' while the guard behaves as
    # 'false' is worse than the feature simply being off.
    egress_forward_proxy_enabled: bool = Field(
        default=False,
        description=(
            "When true, the SSRF-guarded egress clients send a target through the "
            "forward proxy named in HTTPS_PROXY / HTTP_PROXY only when every "
            "address it resolves to is on the public internet. Needed where the "
            "registry has no direct internet egress. A target resolving to an "
            "internal address stays direct and IP-pinned with no further "
            "configuration, so internal MCP servers are unaffected. On the proxied "
            "route the guard still resolves the host and classifies every answer, "
            "and cloud/workload credential, metadata, link-local, reserved and "
            "multicast addresses stay hard-denied, but the request is dialed by "
            "hostname instead of a pinned IP, so DNS-rebinding protection is "
            "relaxed for public destinations only. NO_PROXY is an override for "
            "public addresses reachable directly. Credential-bearing profiles "
            "(egress OAuth, federation, egress upstream) accept only https targets "
            "through a proxy, so the secret stays inside the CONNECT tunnel. "
            "Requires the pod to resolve external DNS, because classification runs "
            "before the CONNECT. See docs/forward-proxy-egress.md."
        ),
    )

    # TLS-intercepting proxy support. Follows the existing CA-bundle pattern
    # (PF_ADMIN_CA_BUNDLE, PINGFEDERATE_CA_BUNDLE, KEYCLOAK_CA_BUNDLE): an env var
    # holding a path to a mounted PEM, validated fail-closed at startup.
    # Deliberately NOT SSL_CERT_FILE: ssl.create_default_context(cafile=...)
    # REPLACES the certifi store instead of adding to it, so an operator who points
    # SSL_CERT_FILE at the one CA their proxy team gave them loses TLS to every
    # direct-path target. This setting loads the bundle ON TOP of the default roots.
    egress_forward_proxy_ca_bundle: str = Field(
        default="",
        description=(
            "Path to a PEM CA bundle the SSRF-guarded egress clients trust, in "
            "addition to the default roots. Needed when the forward proxy "
            "terminates TLS and re-signs it with an internal CA, which makes every "
            "proxied upstream certificate fail verification against public roots. "
            "The bundle is also used to verify the connection to the proxy itself "
            "when the proxy endpoint is https. Empty (default) keeps the default "
            "trust store and changes nothing. A path that is missing, unreadable, "
            "or not valid PEM raises at startup rather than falling back, because a "
            "silent fallback surfaces as a certificate error on every proxied "
            "request. Mount the file into the registry and auth-server containers "
            "the same way KEYCLOAK_CA_BUNDLE is mounted. Consumed by both "
            "processes."
        ),
    )
    nginx_config_validation_required: bool = Field(
        default=False,
        description=(
            "Fail closed when a generated nginx config cannot be validated with "
            "'nginx -t' because the nginx binary is absent from this process. "
            "Leave False for single-container and local-dev deployments where the "
            "registry and nginx share a process/image (a missing binary means "
            "there is no nginx to cold-start). Set True for split topologies where "
            "nginx runs in a separate container/sidecar sharing the config volume: "
            "the registry cannot run 'nginx -t' itself, so an unvalidated config "
            "must NOT be promoted (it would poison the sidecar's next cold start). "
            "When True and the binary is absent, the last-known-good config is kept."
        ),
    )

    # Update check (GitHub Releases API for newer registry versions)
    update_check_enabled: bool = Field(
        default=True,
        description=(
            "Enable background polling of the GitHub Releases API to surface "
            "newer registry versions to admins. Set false for air-gapped "
            "deployments or to silence the admin banner."
        ),
    )
    update_check_interval_hours: int = Field(
        default=24,
        ge=1,
        description="Polling interval in hours for the update-check background task.",
    )

    # Federation settings
    registry_id: str | None = None  # Unique identifier for this registry instance in federation
    federation_static_token_auth_enabled: bool = False  # Enable federation static token auth
    federation_static_token: str = ""  # Federation static token for peer registry access
    workday_token_url: str = Field(
        default="https://your-tenant.workday.com/ccx/oauth2/your_instance/token",
        description="Workday OAuth token endpoint URL for ASOR federation (must use HTTPS in production)",
    )

    # Registry Card configuration
    registry_url: str = Field(
        default="http://localhost:8000",
        description="Base URL of this registry instance (HTTPS required in production)",
    )
    registry_organization_name: str = Field(
        default="ACME Inc.",
        description="Organization that operates this registry",
    )
    registry_name: str = Field(
        default="AI Registry",
        description="Human-readable display name for this registry instance",
    )
    registry_description: str | None = Field(
        default=None,
        description="Description of this registry instance",
    )
    registry_contact_email: str | None = Field(
        default=None,
        description="Contact email for registry operators",
    )
    registry_contact_url: str | None = Field(
        default=None,
        description="Documentation or support URL",
    )

    # Keycloak Configuration
    keycloak_enabled: bool = Field(
        default=False,
        description="Enable Keycloak as the identity provider",
    )
    keycloak_url: str = Field(
        default="http://keycloak:8080",
        description="Internal Keycloak URL",
    )
    keycloak_external_url: str = Field(
        default="http://localhost:8080",
        description="External Keycloak URL for browser redirects",
    )
    keycloak_realm: str = Field(
        default="mcp-gateway",
        description="Keycloak realm name",
    )
    keycloak_client_id: str = Field(
        default="mcp-gateway-web",
        description="Keycloak OAuth2 client ID",
    )
    keycloak_client_secret: str = Field(
        default="",
        description="Keycloak OAuth2 client secret",
    )
    keycloak_admin: str = Field(
        default="admin",
        description="Keycloak admin username",
    )
    keycloak_admin_password: str = Field(
        default="",
        description="Keycloak admin password",
    )
    keycloak_m2m_client_id: str = Field(
        default="",
        description="Keycloak M2M (machine-to-machine) client ID",
    )
    keycloak_m2m_client_secret: str = Field(
        default="",
        description="Keycloak M2M (machine-to-machine) client secret",
    )

    # Okta Configuration
    okta_enabled: bool = Field(
        default=False,
        description="Enable Okta as the identity provider",
    )
    okta_domain: str = Field(
        default="",
        description="Okta organization domain (e.g., dev-123456.okta.com)",
    )
    okta_client_id: str = Field(
        default="",
        description="Okta OAuth2 client ID",
    )
    okta_client_secret: str = Field(
        default="",
        description="Okta OAuth2 client secret",
    )
    okta_m2m_client_id: str = Field(
        default="",
        description="Okta M2M (machine-to-machine) client ID",
    )
    okta_m2m_client_secret: str = Field(
        default="",
        description="Okta M2M (machine-to-machine) client secret",
    )
    okta_api_token: str = Field(
        default="",
        description="Okta API token for admin operations",
    )
    okta_auth_server_id: str = Field(
        default="",
        description="Okta authorization server ID",
    )

    # Generic OpenID Connect Configuration (AUTH_PROVIDER=oidc). The auth server
    # does the sign-in; the registry reads these to recognise the gateway's own
    # client and audiences when it checks obo_exchange targets.
    oidc_enabled: bool = Field(
        default=False,
        description="Enable the generic OpenID Connect browser login",
    )
    oidc_issuer: str = Field(
        default="",
        description="Issuer identifier of the OpenID Connect provider",
    )
    oidc_client_id: str = Field(
        default="",
        description="The gateway's OAuth client id at the OpenID Connect provider",
    )
    oidc_client_secret: str = Field(
        default="",
        description="The gateway's OAuth client secret at the OpenID Connect provider",
    )
    oidc_allowed_audiences: str = Field(
        default="",
        description=(
            "Comma or space separated aud values that make an access token valid at "
            "this gateway. Empty means the gateway's canonical resource URL."
        ),
    )

    # Entra ID Configuration
    entra_enabled: bool = Field(
        default=False,
        description="Enable Microsoft Entra ID as the identity provider",
    )
    entra_tenant_id: str = Field(
        default="",
        description="Microsoft Entra ID tenant ID",
    )
    entra_client_id: str = Field(
        default="",
        description="Microsoft Entra ID client ID",
    )
    entra_client_secret: str = Field(
        default="",
        description="Microsoft Entra ID client secret",
    )
    entra_group_admin_id: str = Field(
        default="",
        description="Microsoft Entra ID admin group ID",
    )
    entra_scope_format: str = Field(
        default="v2",
        description=(
            "Entra scope-advertisement form for the PRM `scopes_supported` array: "
            "`v1` or `v2` (default `v2`). Entra v1 requires custom resource scopes "
            "to be requested on /authorize as `api://<app-id-or-uri>/<scope>` "
            "(the bare form is rejected with AADSTS650053); v2 accepts the bare "
            "fragment. Standard OIDC scopes (openid/profile/email/offline_access) "
            "are always advertised bare regardless of this setting. Set to `v1` "
            "only if your Entra app registration exposes v1 (api://) scopes."
        ),
    )
    entra_application_id_uri: str = Field(
        default="",
        description=(
            "Application ID URI registered on the Entra app (e.g. "
            "`api://<app-id>` or a custom `api://<uri>`). Used verbatim as the "
            "v1 scope prefix in the PRM and accepted as a token audience. "
            "Defaults to the app's `api://<client-id>` form when unset."
        ),
    )
    entra_login_base_url: str = Field(
        default="https://login.microsoftonline.com",
        description=(
            "Entra ID login base URL for the gateway's OWN token endpoint, used "
            "by the client_credentials grant that authenticates headless backend "
            "discovery/health against obo_exchange servers. Override for sovereign "
            "clouds: US Gov `https://login.microsoftonline.us`, China "
            "`https://login.partner.microsoftonline.cn`. Mirrors the auth-server's "
            "ENTRA_LOGIN_BASE_URL."
        ),
    )

    # IdP Group Filtering (applies to all identity providers)
    idp_group_filter_prefix: str = Field(
        default="",
        description="Comma-separated prefixes to filter IdP groups in IAM > Groups page",
    )

    # Login-time group allowlist (applies to all identity providers). When set,
    # only these exact group names/IDs are stored in a user's session at login.
    # When empty, the registry auto-derives the allowlist from scope mappings.
    allowed_idp_groups: str = Field(
        default="",
        description=(
            "Comma-separated exact IdP group names/IDs to keep in the session at "
            "login. Empty means auto-derive from scope mappings (recommended)."
        ),
    )

    # M2M direct registration (issue #851)
    m2m_direct_registration_enabled: bool = Field(
        default=True,
        description=(
            "Enable direct M2M client registration API at /api/iam/m2m-clients. "
            "This feature lets admins register M2M client_ids and group mappings "
            "without an IdP Admin API token."
        ),
    )

    # User-to-group fallback for IdPs that don't carry groups in JWTs (issue #1127).
    # Auth server consults the idp_user_groups collection only when the JWT's
    # groups claim is empty AND the token's provider name appears in this list.
    # Annotated with NoDecode so pydantic-settings does NOT try to JSON-parse
    # the env var; the field_validator below handles the CSV split itself.
    idp_user_group_fallback_enabled_providers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["pingfederate"],
        description=(
            "Comma-separated list of IdP providers for which the auth server should "
            "consult the idp_user_groups collection when the JWT's groups claim is "
            "empty. Read from IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS. "
            "Default: 'pingfederate'."
        ),
    )

    @field_validator("idp_user_group_fallback_enabled_providers", mode="before")
    @classmethod
    def _parse_idp_user_group_fallback_enabled_providers(
        cls,
        v: object,
    ) -> list[str]:
        """Accept either a CSV string (from env var) or a list (from defaults).

        Empty/whitespace entries are dropped, and values are lowercased to
        match the case of provider names emitted by the auth layer
        (e.g. 'pingfederate', 'okta').
        """
        if v is None or v == "":
            return []
        if isinstance(v, list):
            return [str(item).strip().lower() for item in v if str(item).strip()]
        if isinstance(v, str):
            return [item.strip().lower() for item in v.split(",") if item.strip()]
        raise ValueError(
            "IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS must be a CSV string or list, "
            f"got {type(v).__name__}"
        )

    # ANS Integration
    ans_integration_enabled: bool = Field(
        default=False,
        description="Enable ANS (Agent Name Service) integration",
    )
    ans_api_endpoint: str = Field(
        default="https://api.godaddy.com",
        description="ANS API base URL",
    )
    ans_api_key: str = Field(
        default="",
        description="GoDaddy API key for ANS",
    )
    ans_api_secret: str = Field(
        default="",
        description="GoDaddy API secret for ANS",
    )
    ans_api_timeout_seconds: int = Field(
        default=30,
        description="ANS API request timeout in seconds",
    )
    ans_sync_interval_hours: int = Field(
        default=6,
        description="ANS background sync interval in hours",
    )
    ans_verification_cache_ttl_seconds: int = Field(
        default=3600,
        description="ANS verification cache TTL in seconds",
    )

    # Application Log Configuration (Issue #886)
    app_log_max_bytes: int = Field(
        default=50 * 1024 * 1024,
        description="Max size per log file in bytes before rotation (default 50 MB)",
    )
    app_log_backup_count: int = Field(
        default=5,
        description="Number of rotated backup log files to keep",
    )
    app_log_centralized_enabled: bool = Field(
        default=True,
        description="Write application logs to centralized application_logs collection",
    )
    app_log_centralized_ttl_days: int = Field(
        default=1,
        description="Days to retain application log entries in centralized store (TTL index)",
    )
    app_log_mongodb_buffer_size: int = Field(
        default=50,
        description="Number of log records to buffer before flushing to MongoDB",
    )
    app_log_mongodb_flush_interval_seconds: float = Field(
        default=5.0,
        description="Seconds between periodic flushes of buffered log records to MongoDB",
    )
    app_log_level: str = Field(
        default="INFO",
        description="Application log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    app_log_excluded_loggers: str = Field(
        default="uvicorn.access,httpx,pymongo,motor",
        description="Comma-separated logger names to exclude from MongoDB log writes",
    )
    app_log_dir: str | None = Field(
        default=None,
        description=(
            "Directory where service log files are written. "
            "When unset, defaults to /var/log/containers/ai-registry in "
            "containers and ./logs in local dev mode. "
            "Each service writes {app_log_dir}/{service_name}.log."
        ),
    )
    app_log_file_format: str = Field(
        default="json",
        description=(
            "Format for service log files. 'json' emits JSON Lines per "
            "docs/logging-standard.md (Splunk-friendly). 'text' emits the "
            "legacy comma-separated format. Console/stdout format is not "
            "affected by this setting."
        ),
    )
    app_log_console_format: str = Field(
        default="json",
        description=(
            "Format for STDOUT/console output. 'json' (default) emits the "
            "same JSON Lines schema as APP_LOG_FILE_FORMAT=json so a "
            "sidecar/agent scraping STDOUT receives structured records. "
            "'text' emits the human-readable comma-separated format if you "
            "want `docker logs` / `kubectl logs` to stay skimmable."
        ),
    )

    # Audit Logging Configuration
    audit_log_enabled: bool = True  # Enable/disable audit logging globally
    audit_log_dir: str = "logs/audit"  # Directory for local audit log files
    audit_log_rotation_hours: int = 1  # Hours between time-based file rotations
    audit_log_rotation_max_mb: int = 100  # Maximum file size in MB before rotation
    audit_log_local_retention_hours: int = (
        1  # Hours to retain local files (default 1 hour, configurable)
    )
    audit_log_health_checks: bool = False  # Whether to log health check requests
    audit_log_static_assets: bool = False  # Whether to log static asset requests

    # Audit Logging MongoDB Configuration
    audit_log_mongodb_enabled: bool = True  # Enable/disable MongoDB storage for audit logs
    audit_log_mongodb_ttl_days: int = 7  # Days to retain audit events in MongoDB (default 7 days)

    # Audit durability guard. When audit logging is enabled, the audit trail is
    # only tamper-resistant and queryable if it lands in a durable store
    # (MongoDB/DocumentDB). Best-effort JSON log lines are NOT a durable audit
    # trail: they can be lost on container restart, are not queryable for
    # forensics, and are trivially rotated away. When this guard is True
    # (default) the application FAILS CLOSED at startup if audit logging is
    # enabled but no durable sink is available, rather than silently degrading to
    # non-durable log lines. Set to False ONLY in local/dev environments where a
    # non-durable audit trail is acceptable; doing so emits a loud startup
    # warning. See threat-model repudiation hardening.
    audit_log_require_durable: bool = True

    # Deployment Mode Configuration
    deployment_mode: DeploymentMode = Field(
        default=DeploymentMode.WITH_GATEWAY,
        description="Deployment mode: with-gateway or registry-only",
    )
    registry_mode: RegistryMode = Field(
        default=RegistryMode.FULL, description="Registry operating mode"
    )

    # Internal/workshop deployment classification (telemetry labels only; see issue
    # #1216). These are self-reported labels for tracing our own internal and workshop
    # deployments in telemetry. They do NOT change access control or network behavior.
    # The cross-field default/correction logic (force to "none" when not internal,
    # default to "dev" when internal and unset) runs at startup in main.py, mirroring
    # the deployment_mode/registry_mode correction pattern.
    internal_only_deployment: bool = Field(
        default=False,
        description=(
            "Marks this as one of our own internal/workshop deployments (not a "
            "community install). Telemetry label only; does not change access control."
        ),
    )
    internal_deployment_type: InternalDeploymentType = Field(
        default=InternalDeploymentType.NONE,
        description=(
            "Classification of an internal deployment: none, dev, workshop, or other. "
            "Forced to 'none' when internal_only_deployment is false; defaults to 'dev' "
            "when internal_only_deployment is true and left unset."
        ),
    )

    # Coding assistant selection for the Server Configuration modal.
    # Empty (default) means all supported assistants are shown.
    # Comma-separated list from the CODING_ASSISTANTS env var, e.g.
    # CODING_ASSISTANTS=cursor,claude-code
    coding_assistants: str = Field(
        default="",
        description=(
            "Comma-separated allowlist of coding assistants shown in the UI config modal. "
            "Empty means show all. Supported values: cursor, roo-code, claude-code, kiro."
        ),
    )

    @property
    def coding_assistants_list(self) -> list[str]:
        """Parse coding_assistants CSV into a list, stripping whitespace."""
        if not self.coding_assistants:
            return []
        return [item.strip() for item in self.coding_assistants.split(",") if item.strip()]

    # Tab visibility overrides (AND-ed with REGISTRY_MODE feature flags)
    show_servers_tab: bool = Field(default=True, description="Show MCP Servers tab in UI")
    show_virtual_servers_tab: bool = Field(
        default=True, description="Show Virtual MCP Servers tab in UI"
    )
    show_skills_tab: bool = Field(default=True, description="Show Skills tab in UI")
    show_agents_tab: bool = Field(default=True, description="Show Agents tab in UI")

    # Telemetry settings (anonymous usage tracking)
    telemetry_enabled: bool = Field(
        default=True,
        description="Enable anonymous telemetry (startup ping). Opt-out: MCP_TELEMETRY_DISABLED=1",
    )
    telemetry_opt_out: bool = Field(
        default=False,
        description="Disable daily heartbeat telemetry only. Opt-out: MCP_TELEMETRY_OPT_OUT=1",
    )
    telemetry_heartbeat_interval_minutes: int = Field(
        default=1440,
        description="Heartbeat telemetry interval in minutes (default: 1440 = 24 hours). MCP_TELEMETRY_HEARTBEAT_INTERVAL_MINUTES=1440",
    )
    telemetry_endpoint: str = Field(
        default="https://m3ijrhd020.execute-api.us-east-1.amazonaws.com/v1/collect",
        description="HTTPS endpoint for telemetry collector (must be HTTPS; supports self-hosted)",
    )
    telemetry_debug: bool = Field(
        default=False,
        description="Log telemetry payloads instead of sending (for debugging)",
    )
    telemetry_imds_probe_disabled: bool = Field(
        default=False,
        description=(
            "Disable IMDS probing in cloud detection (opt-out). "
            "When true, registry will only use env vars, DMI files, ECS "
            "metadata URI, and k8s node-name heuristics to detect the cloud "
            "provider. MCP_TELEMETRY_IMDS_PROBE_DISABLED=1"
        ),
    )
    mcp_cloud_provider: str | None = Field(
        default=None,
        description=(
            "Operator-supplied cloud provider override. Takes precedence over "
            "the auto-detection cascade and the admin-UI hint. "
            "Allowed: aws, azure, gcp, on_premises, other."
        ),
    )

    @field_validator("ide_connect_scope", mode="before")
    @classmethod
    def _validate_ide_connect_scope(cls, v: str | None) -> str:
        # Constrain to Claude Code's known scopes so the value can never inject
        # arbitrary tokens into the displayed `claude mcp add` snippet. Anything
        # else (including a typo) is dropped back to "" -> flag omitted.
        if v is None:
            return ""
        v_lower = str(v).strip().lower()
        if v_lower == "":
            return ""
        if v_lower not in {"local", "project", "user"}:
            import logging as _logging

            display = v_lower[:16] + ("..." if len(v_lower) > 16 else "")
            _logging.getLogger(__name__).warning(
                f"IDE_CONNECT_SCOPE={display!r} is not a valid Claude Code scope "
                "(local|project|user); ignoring"
            )
            return ""
        return v_lower

    @field_validator("mcp_cloud_provider")
    @classmethod
    def _validate_cloud_provider(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        v_lower = v.strip().lower()
        if v_lower not in {"aws", "azure", "gcp", "on_premises", "other"}:
            display = v[:16] + ("..." if len(v) > 16 else "")
            import logging as _logging

            _logging.getLogger(__name__).warning(
                f"MCP_CLOUD_PROVIDER={display!r} is not a valid value; ignoring"
            )
            return None
        return v_lower

    @field_validator("mcp_token_default_ttl_hours", "mcp_token_max_ttl_hours")
    @classmethod
    def _bound_mcp_token_ttl_hours(
        cls,
        v: int,
    ) -> int:
        """Bound an MCP-token TTL setting to a safe range (fail closed).

        Floors any value at 1 hour and caps it at the hardcoded absolute ceiling
        MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS (168h / 7 days). Applies to both the
        default and the max TTL settings so a misconfiguration can never grant an
        unbounded or non-positive token lifetime. A clamp is logged so the
        operator sees that their value was adjusted. Issue #1477.

        Args:
            v: The configured TTL in hours.

        Returns:
            The value clamped to [1, MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS].
        """
        import logging as _logging

        bounded = min(max(v, 1), MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS)
        if bounded != v:
            _logging.getLogger(__name__).warning(
                "MCP token TTL setting %s clamped to %s (allowed range 1..%s hours)",
                v,
                bounded,
                MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS,
            )
        return bounded

    @field_validator("session_max_age_seconds")
    @classmethod
    def _require_positive_session_lifetime(
        cls,
        v: int,
    ) -> int:
        """Refuse a session lifetime of zero or less (fail closed).

        Both services build these settings at startup, so either one refuses
        to start rather than set cookies that expire at once or sign sessions
        nobody can verify.

        Args:
            v: The configured lifetime in seconds.

        Returns:
            The lifetime, unchanged.

        Raises:
            ValueError: The lifetime is zero or negative.
        """
        if v <= 0:
            raise ValueError(
                f"SESSION_MAX_AGE_SECONDS must be a positive number of seconds, got {v}. "
                "Set it to the browser session lifetime (default 28800, 8 hours) on the "
                "registry and the auth server, or unset it."
            )
        return v

    # Demo server configuration
    disable_ai_registry_tools_server: bool = Field(
        default=False,
        description="Disable auto-registration of the built-in airegistry-tools server on startup. Set DISABLE_AI_REGISTRY_TOOLS_SERVER=true to opt out.",
    )

    # Tool-level access enforcement (Issue #1026)
    mcp_tools_list_filter_enabled: bool = Field(
        default=True,
        description=(
            "Enable filtering of MCP tools/list JSON-RPC responses per "
            "user tool scope. REST endpoints always filter regardless."
        ),
    )
    mcp_proxy_max_body_bytes: int = Field(
        default=2 * 1024 * 1024,
        ge=1024,
        description=(
            "Maximum buffered size for MCP tools/list upstream responses "
            "before the proxy hop returns 413. Raise only for servers "
            "with unusually large tool catalogs."
        ),
    )
    mcp_proxy_timeout: float = Field(
        default=30.0,
        ge=1.0,
        description=(
            "Timeout (seconds) for the auth-server proxy hop's upstream MCP "
            "request, response included: an upstream that keeps the response "
            "open is cut with a 504 when it expires. Raise for servers with "
            "long-running tools. The generated "
            "/mcp-proxy/ nginx blocks derive their proxy_read_timeout from this "
            "value (plus a 30s buffer), so raising it lifts the whole proxy "
            "chain; no separate nginx change is needed."
        ),
    )
    propagate_trace_context_to_backends: bool = Field(
        default=False,
        description=(
            "Send the gateway's W3C trace context on requests the auth server proxies "
            "to a backend: MCP servers on /mcp-proxy, and skills, agents and custom "
            "entities on the generic proxy. A backend that exports spans then appears "
            "under the gateway's trace. Off by default: a trace id tells a third-party "
            "backend that the call exists in your tracing system. On the MCP hop the "
            "client's traceparent and tracestate are replaced; baggage is not changed. "
            "The generic proxy sends the gateway's traceparent only. "
            "Calls the registry makes by itself (health checks, tool discovery, agent "
            "card and skill fetches) never send trace context, whatever this is set to."
        ),
    )
    tool_filter_audit_log_level: str = Field(
        default="INFO",
        description=(
            "Launch-window override for tool-pruning audit log verbosity. "
            "Valid values: DEBUG, INFO, WARNING."
        ),
    )

    internal_token_ttl_seconds: int = Field(
        default=30,
        ge=5,
        description=(
            "Lifetime (seconds) of the /validate-minted /mcp-proxy internal "
            "token; the replay-window cap. Short by design."
        ),
    )
    internal_token_leeway_seconds: int = Field(
        default=5,
        ge=0,
        description=(
            "Clock-skew leeway (seconds) on the /mcp-proxy internal token exp/iat checks."
        ),
    )

    # --- Gateway generic-proxy feature (registry-consumed subset) ---------------
    # These four are read by the registry (nginx config generation + egress
    # validation at registration). The seven runtime knobs consumed by the
    # auth-server live in the auth_server config. All security-relevant toggles
    # default to the SAFE value: the feature ships disabled and fails closed.
    gateway_generic_proxy_enabled: bool = Field(
        default=False,
        description=(
            "Master switch for generating generic-proxy nginx location blocks "
            "for proxied non-MCP entities. Defaults false: the feature ships "
            "dark. When false, only MCP/virtual blocks are generated (pre-feature "
            "behavior) and NO extra per-tick DB queries are issued. Do not enable "
            "until the network egress policy (SSRF layer 1) is deployed and the "
            "registration-time resolve-and-validate + CSRF defenses are in place."
        ),
    )
    gateway_canonical_namespace_enabled: bool = Field(
        default=False,
        description=(
            "Emit canonical /entity_type/path nginx blocks alongside the legacy "
            "flat /path aliases. Defaults false until the /validate "
            "entity-derivation and canonical-alias minting changes land "
            "(otherwise canonical MCP aliases 401 and existing scopes 403 on "
            "canonical URLs)."
        ),
    )
    gateway_proxy_prefix: str = Field(
        default="gateway",
        description=(
            "URL path segment that namespaces every auto-generated client-facing "
            "proxy route. The client connects to /{prefix}/{entity_type}/{name}; "
            "the registry derives this path automatically from the entity's type "
            "and registered path, so operators never hand-enter the client path "
            "(they only provide the backend/origin proxy_target_url). Rendered "
            "verbatim into nginx location directives, so it is restricted to a "
            "single URL-safe path segment (letters, digits, hyphen, underscore)."
        ),
    )

    @field_validator("gateway_proxy_prefix")
    @classmethod
    def _validate_gateway_proxy_prefix(
        cls,
        v: str,
    ) -> str:
        """Reject anything that is not a single URL-safe path segment.

        This value is rendered verbatim into an nginx ``location`` path, so a
        slash, whitespace, or config-special character would either break the
        reload or open a path-injection surface. Enforce a strict single-segment
        grammar (no leading/trailing slash, no embedded separators) at load time.
        """
        stripped = v.strip().strip("/")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stripped):
            raise ValueError(
                f"gateway_proxy_prefix={v!r} is not a valid path segment "
                "(expected letters, digits, hyphen, or underscore; no slashes)"
            )
        return stripped

    gateway_proxy_allow_private_targets: bool = Field(
        default=False,
        description=(
            "SSRF egress policy. When false (default), proxy_target_url hosts in "
            "loopback/private/reserved ranges are rejected at registration and "
            "render. Link-local/metadata (169.254.0.0/16, fe80::/10) and the "
            "unspecified address (0.0.0.0, ::) are denied regardless of this "
            "flag. Set true only for trusted on-cluster service URLs."
        ),
    )
    gateway_generic_client_max_body_size: str = Field(
        default="1m",
        description=(
            "nginx client_max_body_size for generic-proxy location blocks — "
            "bounds the inbound REQUEST body. Distinct from the auth-server's "
            "GENERIC_PROXY_MAX_BODY_BYTES response cap. nginx defaults to 1m; "
            "raise for upload-heavy proxied backends. Must be an nginx size "
            "token: digits with an optional k/m/g suffix (e.g. 1m, 512k, 2G)."
        ),
    )

    @field_validator("gateway_generic_client_max_body_size")
    @classmethod
    def _validate_client_max_body_size(
        cls,
        v: str,
    ) -> str:
        """Reject anything that is not a valid nginx size token.

        This value is rendered verbatim into an nginx ``client_max_body_size``
        directive, so an invalid token would break the config reload for every
        route on the replica, and an unsanitized value would be a config-injection
        surface. Enforce the strict nginx size grammar at config-load time.
        """
        if not re.fullmatch(r"\d+[kKmMgG]?", v):
            raise ValueError(
                f"gateway_generic_client_max_body_size={v!r} is not a valid nginx "
                "size token (expected digits with an optional k/m/g suffix, e.g. 1m)"
            )
        return v

    gateway_generic_require_bearer_for_writes: bool = Field(
        default=True,
        description=(
            "CSRF defense for the generic-proxy hop. When true (default), a "
            "state-changing verb (anything but GET/HEAD/OPTIONS) on a generic "
            "route is refused (403 at /validate, before any token mint) if the "
            "caller authenticated with a session cookie rather than a Bearer "
            "token. A browser carrying only an ambient session cookie "
            "therefore cannot perform cross-site DELETE/PUT/PATCH; programmatic "
            "Bearer callers are unaffected. Relax only for a trusted same-site "
            "deployment. Consumed by the auth-server."
        ),
    )
    generic_proxy_max_body_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        description=(
            "Upper bound (bytes) on the buffered UPSTREAM RESPONSE body the "
            "generic hop reads before returning (mirrors MCP_PROXY_MAX_BODY_BYTES). "
            "The hop is unary/response-buffering in v1, so worst-case transient "
            "heap is roughly this times gateway_generic_max_concurrency — size "
            "both against the auth-server memory limit. Distinct from the nginx "
            "gateway_generic_client_max_body_size (inbound request body). "
            "Consumed by the auth-server."
        ),
    )
    gateway_generic_max_concurrency: int = Field(
        default=32,
        ge=1,
        description=(
            "Semaphore cap on in-flight buffered generic-hop requests (OOM guard). "
            "Worst-case auth-server heap from buffering approx = "
            "generic_proxy_max_body_bytes * this. Streaming requests use a "
            "separate pool. Consumed by the auth-server."
        ),
    )
    gateway_generic_stream_max_concurrency: int = Field(
        default=8,
        ge=1,
        description=(
            "Separate semaphore cap for long-lived generic streaming requests. "
            "Isolation prevents streams from exhausting buffered request capacity. "
            "Consumed by the auth-server."
        ),
    )
    gateway_generic_acquire_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        description=(
            "Maximum seconds a generic request may wait for its buffered or "
            "streaming concurrency slot before failing with 503. Consumed by the "
            "auth-server."
        ),
    )
    gateway_generic_stream_max_duration_seconds: int = Field(
        default=3600,
        ge=1,
        description=(
            "Absolute lifetime in seconds for one generic streaming response. "
            "This remains enforced even when chunks continue to arrive. Consumed "
            "by the auth-server."
        ),
    )
    gateway_generic_stream_max_bytes: int = Field(
        default=100 * 1024 * 1024,
        ge=1024,
        description=(
            "Maximum raw response bytes forwarded by one generic stream before "
            "the auth-server terminates it."
        ),
    )
    gateway_generic_stream_read_timeout_seconds: int = Field(
        default=3600,
        ge=1,
        description=(
            "nginx proxy_read_timeout (seconds) for generic-proxy routes whose "
            "entity has proxy_streaming=true. Long by design: an SSE / token-"
            "streaming upstream (e.g. an LLM proxied as a custom type) can be idle "
            "between chunks for a while. Only affects streaming routes; buffered "
            "generic routes keep nginx's default read timeout. Rendered into the "
            "nginx config by the registry (not read by the auth-server)."
        ),
    )
    gateway_generic_tls_verify: str = Field(
        default="true",
        description=(
            "TLS verification for the generic hop's httpx client to HTTPS "
            "targets. 'true' = verify against the system trust store (default); a "
            "filesystem path = custom CA bundle (private-CA dashboards); 'false' = "
            "disable verification (NOT recommended; emits a startup WARNING). "
            "Passed to httpx.AsyncClient(verify=...). Consumed by the auth-server."
        ),
    )
    gateway_egress_selfcheck_enabled: bool = Field(
        default=True,
        description=(
            "Startup egress self-check. When the generic proxy is enabled, the "
            "auth-server probe-connects to the cloud metadata IPs; if EITHER is "
            "reachable (egress not actually restricted), it logs CRITICAL, emits "
            "gateway_egress_policy_unverified=1, and DISABLES the generic-proxy "
            "feature for this process (NOT pod readiness). Opt out only where the "
            "metadata IP is legitimately reachable but proxying is constrained "
            "another way. Consumed by the auth-server."
        ),
    )

    @property
    def nginx_updates_enabled(self) -> bool:
        """Check if nginx updates should be performed."""
        return self.deployment_mode == DeploymentMode.WITH_GATEWAY

    @property
    def a2a_reverse_proxy_effective(self) -> bool:
        """Whether A2A reverse-proxy routing is ACTUALLY active.

        The A2A_REVERSE_PROXY_ENABLED flag only takes effect in with-gateway
        mode: registry-only mode has no gateway to proxy through, so agent
        routing is force-disabled there even when the flag is set. This is the
        single source of truth every A2A path must consult (nginx block
        generation, the registration url/proxy_pass_url rewrite) so behavior
        cannot drift between them.
        """
        return self.a2a_reverse_proxy_enabled and self.nginx_updates_enabled

    # UI Title Configuration
    ui_title: str | None = Field(
        default=None,
        description=(
            "Override for the UI title shown in the header, login, and logout pages. "
            "When unset (or empty/whitespace-only), the title defaults to "
            "'AI Gateway & Registry' for with-gateway mode and 'AI Registry' for "
            "registry-only mode."
        ),
    )

    @property
    def effective_ui_title(self) -> str:
        """Return the resolved UI title.

        Reads ``self.deployment_mode``, which has already been auto-corrected by
        ``_apply_mode_corrections`` in ``registry/main.py`` at startup, so this
        property always sees the post-correction value.
        """
        if self.ui_title and self.ui_title.strip():
            return self.ui_title
        if self.deployment_mode == DeploymentMode.REGISTRY_ONLY:
            return "AI Registry"
        return "AI Gateway & Registry"

    # Registration deduplication. Advisory checks that surface
    # likely-duplicate entities (servers, agents, skills) before a user
    # registers a new one. The /check-duplicates endpoints are always
    # available; this setting only controls whether the registration
    # form pre-flights the check and renders the modal hint.
    dedup_registration_hint_enabled: bool = Field(
        default=True,
        description=(
            "When true, the registration form pre-flights "
            "/api/<entity>/check-duplicates and renders a hint modal "
            "if matches are found. When false, the form submits "
            "straight to /register without checking. The endpoint and "
            "service themselves remain available regardless."
        ),
    )
    dedup_score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum cosine similarity (0..1) for an advisory match. Leave "
            "unset to take the default calibrated for the configured "
            "embeddings model (see DEDUP_THRESHOLD_BY_EMBEDDINGS_MODEL); a "
            "value here overrides that. Cosine scales are not comparable "
            "across models, which is why there is no single sensible number: "
            "on all-MiniLM-L6-v2 unrelated pairs land at 0.00-0.25 and "
            "genuine duplicates at 0.50-0.83, while on "
            "openai/text-embedding-ada-002 the same corpus puts unrelated "
            "pairs at 0.73-0.78 and genuine duplicates at 0.83-0.92. Read "
            "the effective value from effective_dedup_score_threshold."
        ),
    )

    dedup_max_suggestions: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Cap on the number of duplicate suggestions returned.",
    )

    @field_validator("dedup_score_threshold", mode="before")
    @classmethod
    def _empty_threshold_is_unset(cls, v: object) -> object:
        """Treat a blank value as unset rather than as a parse error.

        Every deployment surface passes this through a template
        (``${DEDUP_SCORE_THRESHOLD:-}`` on Compose, ``tostring(null)`` on
        Terraform, ``"" | b64enc`` on Helm), so "not configured" arrives as an
        empty string rather than an absent variable.
        """
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @property
    def effective_dedup_score_threshold(self) -> float:
        """Resolved advisory threshold: operator value, else per-model default.

        Resolution order, which :meth:`dedup_threshold_source` reports for
        logging: an explicit ``DEDUP_SCORE_THRESHOLD`` wins; otherwise the
        default calibrated for the configured embeddings model; otherwise
        ``DEDUP_THRESHOLD_UNKNOWN_MODEL_DEFAULT``, which is deliberately
        conservative because an uncalibrated model can put unrelated pairs
        anywhere.
        """
        if self.dedup_score_threshold is not None:
            return self.dedup_score_threshold
        model = (self.embeddings_model_name or "").lower()
        for fragment, threshold in DEDUP_THRESHOLD_BY_EMBEDDINGS_MODEL.items():
            if fragment in model:
                return threshold
        return DEDUP_THRESHOLD_UNKNOWN_MODEL_DEFAULT

    @property
    def dedup_threshold_source(self) -> str:
        """Where :attr:`effective_dedup_score_threshold` came from."""
        if self.dedup_score_threshold is not None:
            return "configured"
        model = (self.embeddings_model_name or "").lower()
        for fragment in DEDUP_THRESHOLD_BY_EMBEDDINGS_MODEL:
            if fragment in model:
                return f"model-default:{fragment}"
        return "unknown-model-default"

    # Storage Backend Configuration
    storage_backend: str = Field(
        default="mongodb-ce",
        description=(
            "Storage backend selection. Accepted values: "
            "documentdb, mongodb-ce, mongodb, mongodb-atlas. "
            "mongodb, mongodb-atlas, and mongodb-ce are aliases that route to "
            "the same MongoDB/DocumentDB repositories. documentdb is retained "
            "for AWS DocumentDB-specific auth (SCRAM-SHA-1). Unknown values "
            "fail startup with a clear error listing accepted values. "
            "The 'file' backend was removed in v1.24.8."
        ),
    )

    # Per-User Egress Credential Vault (third-party OBO support)
    egress_auth_enabled: bool = Field(
        default=False,
        description="Switch for the per-user egress credential vault feature.",
    )
    secret_store_backend: str = Field(
        default="openbao",
        description=(
            "Secret store for per-user egress tokens. Accepted values: secrets-manager, openbao."
        ),
    )
    egress_oauth_callback_base_url: str = Field(
        default="",
        description=(
            "Public base URL for the egress OAuth callback "
            "({base}/oauth2/egress/callback). Empty means derive from "
            "registry_url; if neither is set, startup fails when "
            "egress_auth_enabled."
        ),
    )
    egress_token_refresh_skew_seconds: int = Field(
        default=300,
        description="Refresh an access token when it expires within this window.",
    )
    egress_refresh_worker_interval_seconds: int = Field(
        default=120,
        description="Background refresh-loop scan interval; 0 disables the proactive sweep.",
    )
    egress_state_ttl_seconds: int = Field(
        default=600,
        description="Lifetime of the signed+encrypted OAuth consent state.",
    )
    egress_pat_max_ttl_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description=(
            "Longest lifetime, in days, a user may choose when storing a personal "
            "access token (pat egress mode). A PAT never lives forever."
        ),
    )
    egress_http_pool_max_connections: int = Field(
        default=100,
        ge=1,
        le=10000,
        description=(
            "Max total connections per pooled egress httpx client (shared across "
            "OBO/3LO/vend/OAuth-callback/MCP-proxy-stream/health). Bounds FD and "
            "ephemeral-port use under burst. Every in-flight MCP tool call through "
            "the auth-server holds one connection for up to MCP_PROXY_TIMEOUT."
        ),
    )
    egress_http_pool_max_keepalive: int = Field(
        default=20,
        ge=0,
        le=10000,
        description=(
            "Max idle keep-alive connections per pooled egress client. Clamped to "
            "egress_http_pool_max_connections at startup."
        ),
    )
    egress_http_pool_keepalive_expiry_seconds: float = Field(
        default=30.0,
        ge=0,
        le=600,
        description=(
            "Idle keep-alive expiry (seconds) for pooled egress clients. Set below "
            "the shortest upstream/LB idle timeout to minimize keep-alive resets."
        ),
    )
    egress_http_pool_connect_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description=(
            "httpx transport connect-establishment retries for pooled egress "
            "clients (covers connect failures; an app-level single retry covers a "
            "reset on keep-alive reuse)."
        ),
    )

    @field_validator("egress_http_pool_max_keepalive")
    @classmethod
    def _clamp_egress_pool_keepalive(cls, v: int, info: ValidationInfo) -> int:
        # max_keepalive must not exceed max_connections; the field is declared
        # after max_connections, so info.data carries the validated value.
        max_conn = info.data.get("egress_http_pool_max_connections")
        if isinstance(max_conn, int) and v > max_conn:
            return max_conn
        return v

    egress_consent_use_elicitation: bool = Field(
        default=False,
        description=(
            "How consent is delivered on a tools/call (etc.) for an unconnected "
            "egress server. False (default, LLD baseline): a SUCCESSFUL tool "
            "result with isError=true whose text carries the connect URL -- works "
            "on every MCP client. True (enhancement): a -32042 "
            "URLElicitationRequiredError -- cleaner UX but only on clients that "
            "understand url-mode elicitation (others may swallow it). With True, "
            "an MCP 2026-07-28 client that declares URL elicitation gets an "
            "input_required result instead of -32042."
        ),
    )
    egress_registry_internal_url: str = Field(
        default="http://registry:8091",
        description=(
            "Internal URL auth_server uses to reach the registry's egress-token "
            "vend endpoint. The registry app binds loopback, so this goes through "
            "nginx on a DEDICATED INTERNAL listener (registry:8091 -> 127.0.0.1:7860) "
            "that is never published to the host / routed by the public Ingress, so "
            "the vend is unreachable except by the auth_server over the cluster network."
        ),
    )
    egress_obo_allowed_audiences: str = Field(
        default="",
        description=(
            "Optional operator allowlist for obo_exchange target_audience values "
            "(whitespace-separated). When non-empty, a server may only register an "
            "obo_exchange target_audience present in this exact set -- the "
            "authoritative positive control. When empty (default), a shape "
            "heuristic applies instead: the target must be an internal MCP "
            "server's own IdP audience (an 'api://...' App ID URI or a bare "
            "client-id/GUID), never an 'https://' host URL, so shared first-party "
            "resources (Microsoft Graph, ARM, Key Vault, incl. sovereign clouds) "
            "are rejected regardless of host spelling. Set this to lock obo down to "
            "an explicit, audited set of internal server audiences."
        ),
    )
    egress_obo_cache_enabled: bool = Field(
        default=False,
        description=(
            "Opt-in: cache exchanged OBO tokens in the per-user SecretStore so "
            "repeated calls by the same principal to the same audience reuse a "
            "still-valid token instead of re-exchanging. Default off preserves the "
            "stateless per-request exchange. On a hit the gateway skips the IdP's "
            "per-request re-authorization for up to the reuse window -- keep the "
            "max TTL small (or off) where per-call conditional-access matters."
        ),
    )
    egress_obo_cache_max_ttl_seconds: int = Field(
        default=300,
        ge=1,
        le=3600,
        description=(
            "Hard cap (seconds) on the OBO cache reuse window, applied below the "
            "token's real expiry. Bounds revocation/CA-re-evaluation latency on hits."
        ),
    )
    egress_obo_cache_expiry_skew_seconds: int = Field(
        default=30,
        ge=1,
        le=600,
        description=(
            "Never reuse a cached OBO token within this many seconds of its expiry "
            "(applied once, on read). Must be < EGRESS_OBO_CACHE_MAX_TTL_SECONDS."
        ),
    )
    auth_server_nginx_marker_secret: str = Field(
        default="",
        description=(
            "Shared secret: nginx force-sets it as X-Validate-Source-Secret on "
            "the /validate subrequest; auth_server mints the mcp-proxy, generic-proxy "
            "and registry API tokens only when it matches, so a direct :8888 /validate "
            "call with a forged routing header cannot obtain one. Always required: "
            "startup fails when it is unset or shorter than 32 bytes, and an empty marker "
            "mints nothing. Rotate it on registry and auth_server together; during a "
            "mismatch every registry API request returns 401. Treat as a secret."
        ),
    )
    aws_secrets_region: str = Field(
        default="",
        description="AWS region for Secrets Manager (secret_store_backend=secrets-manager).",
    )
    secrets_manager_kms_key_id: str = Field(
        default="",
        description="Optional CMK for Secrets Manager envelope encryption.",
    )
    secrets_manager_path_prefix: str = Field(
        default="mcp/egress",
        description="Secret name prefix for the egress vault in Secrets Manager.",
    )
    egress_credential_encryption_key: str = Field(
        default="",
        description=(
            "Application-layer root key for AEAD encryption of per-user egress "
            "credentials before they are handed to the secret-store backend "
            "(Secrets Manager / OpenBao). When set (>= 32 chars), StoredToken "
            "payloads are AES-256-GCM encrypted under a per-principal HKDF-derived "
            "key; the vault holds ciphertext only. When empty, credentials are "
            "persisted as plaintext (legacy behavior). Must be kept OUTSIDE the "
            "secret-store trust boundary this feature protects. NOTE: key "
            "rotation is a destructive cutover -- there is currently a single "
            "active key, so changing this value makes existing ciphertext "
            "undecryptable (fail-closed) and forces affected users to reconnect."
        ),
    )
    egress_credential_require_encrypted: bool = Field(
        default=False,
        description=(
            "Terminal strict mode for the egress credential vault. When true "
            "(and EGRESS_CREDENTIAL_ENCRYPTION_KEY is set), reads REJECT any "
            "legacy plaintext entry instead of accepting it, so a write-capable "
            "attacker on the secret-store backend cannot downgrade an encrypted "
            "entry to plaintext (or inject a plaintext token) and have it vended. "
            "Enable only AFTER migration has re-encrypted all existing entries "
            "(new writes and read-repair happen automatically once the key is set)."
        ),
    )
    openbao_addr: str = Field(
        default="",
        description="OpenBao server address (secret_store_backend=openbao).",
    )
    openbao_namespace: str = Field(default="", description="OpenBao namespace (optional).")
    openbao_kv_mount: str = Field(default="secret", description="OpenBao KV v2 mount point.")
    openbao_auth_method: str = Field(
        default="token",
        description="OpenBao auth method: token | kubernetes | approle.",
    )
    openbao_role: str = Field(default="", description="OpenBao role for kubernetes/approle auth.")
    openbao_auth_mount: str = Field(
        default="",
        description=(
            "Mount path of the OpenBao auth method selected by OPENBAO_AUTH_METHOD "
            "(kubernetes or approle). Empty keeps the method's default path "
            "(auth/kubernetes, auth/approle). Set it when the method is mounted "
            "elsewhere, e.g. one kubernetes mount per cluster on a shared Vault."
        ),
    )

    @field_validator("app_log_dir", mode="before")
    @classmethod
    def _validate_app_log_dir(
        cls,
        v: str | None,
    ) -> str | None:
        """Reject non-absolute APP_LOG_DIR and paths containing '..'.

        Operator-supplied config; we validate at startup to fail fast with a
        clear message instead of letting the container silently fall back to
        console-only logging after a mkdir error.
        """
        if v is None or v == "":
            return None
        if not isinstance(v, str):
            raise ValueError(f"APP_LOG_DIR must be a string, got {type(v).__name__}")
        if not v.startswith("/"):
            raise ValueError(f"APP_LOG_DIR must be an absolute path, got {v!r}")
        if ".." in Path(v).parts:
            raise ValueError(f"APP_LOG_DIR must not contain '..' segments, got {v!r}")
        return v

    @field_validator("app_log_file_format", mode="before")
    @classmethod
    def _validate_app_log_file_format(
        cls,
        v: str,
    ) -> str:
        """Accept only 'json' (new default) or 'text' (legacy back-compat)."""
        if v is None:
            return "json"
        if not isinstance(v, str):
            raise ValueError(f"APP_LOG_FILE_FORMAT must be a string, got {type(v).__name__}")
        normalized = v.strip().lower()
        if normalized not in ("json", "text"):
            raise ValueError(f"APP_LOG_FILE_FORMAT must be 'json' or 'text', got {v!r}")
        return normalized

    @field_validator("app_log_console_format", mode="before")
    @classmethod
    def _validate_app_log_console_format(
        cls,
        v: str,
    ) -> str:
        """Accept only 'text' (default, human-readable) or 'json' (JSONL)."""
        if v is None:
            return "text"
        if not isinstance(v, str):
            raise ValueError(f"APP_LOG_CONSOLE_FORMAT must be a string, got {type(v).__name__}")
        normalized = v.strip().lower()
        if normalized not in ("json", "text"):
            raise ValueError(f"APP_LOG_CONSOLE_FORMAT must be 'json' or 'text', got {v!r}")
        return normalized

    @field_validator("storage_backend", mode="before")
    @classmethod
    def _validate_storage_backend(
        cls,
        v: str | None,
    ) -> str:
        """Reject unknown STORAGE_BACKEND values at startup.

        Empty string and None coerce to "mongodb-ce" (the default since
        v1.24.8). Any other value is normalized (stripped, lowercased) and
        compared against ALLOWED_STORAGE_BACKENDS. The legacy "file" value
        is rejected with an actionable migration message.

        Safe to echo v in the error: storage_backend is a non-secret config
        name. Do not copy this pattern for fields that could hold credentials.
        """
        if v is None or v == "":
            return "mongodb-ce"
        if not isinstance(v, str):
            raise ValueError(f"STORAGE_BACKEND must be a string, got {type(v).__name__}")
        normalized = v.strip().lower()
        if normalized == "file":
            raise ValueError(
                "The 'file' storage backend was removed in v1.24.8. "
                "Set STORAGE_BACKEND to 'mongodb-ce' or 'documentdb'. "
                "To migrate existing data, run: "
                "python scripts/migrate-file-to-mongodb.py"
            )
        if normalized not in ALLOWED_STORAGE_BACKENDS:
            accepted = ", ".join(sorted(ALLOWED_STORAGE_BACKENDS))
            raise ValueError(f"Invalid STORAGE_BACKEND={v!r}. Accepted values: {accepted}.")
        return normalized

    @field_validator("secret_store_backend", mode="before")
    @classmethod
    def _validate_secret_store_backend(
        cls,
        v: str | None,
    ) -> str:
        """Reject unknown SECRET_STORE_BACKEND values at startup.

        Empty/None coerce to "openbao" (the default). Other values are
        normalized and checked against ALLOWED_SECRET_STORES. Non-secret config
        name, so echoing v in the error is safe. The egress-requires-Mongo
        cross-field check lives in the model validator below, not here
        (single-field validators can't see sibling fields).
        """
        if v is None or v == "":
            return "openbao"
        if not isinstance(v, str):
            raise ValueError(f"SECRET_STORE_BACKEND must be a string, got {type(v).__name__}")
        normalized = v.strip().lower()
        if normalized not in ALLOWED_SECRET_STORES:
            accepted = ", ".join(sorted(ALLOWED_SECRET_STORES))
            raise ValueError(f"Invalid SECRET_STORE_BACKEND={v!r}. Accepted values: {accepted}.")
        return normalized

    @field_validator("internal_deployment_type", mode="before")
    @classmethod
    def _validate_internal_deployment_type(
        cls,
        v: str | None,
    ) -> str:
        """Reject unknown INTERNAL_DEPLOYMENT_TYPE values at startup.

        Empty string and None coerce to "none". Any other value is normalized
        (stripped, lowercased) and compared against the InternalDeploymentType
        members. Unknown values raise ValueError listing the accepted values.

        Safe to echo v in the error: this is a non-secret config name.
        """
        if v is None or v == "":
            return InternalDeploymentType.NONE.value
        if isinstance(v, InternalDeploymentType):
            return v.value
        if not isinstance(v, str):
            raise ValueError(f"INTERNAL_DEPLOYMENT_TYPE must be a string, got {type(v).__name__}")
        normalized = v.strip().lower()
        valid = {t.value for t in InternalDeploymentType}
        if normalized not in valid:
            accepted = ", ".join(sorted(valid))
            raise ValueError(
                f"Invalid INTERNAL_DEPLOYMENT_TYPE={v!r}. Accepted values: {accepted}."
            )
        return normalized

    # DocumentDB Configuration (only used when storage_backend="documentdb" or "mongodb-ce")
    documentdb_host: str = "localhost"
    documentdb_port: int = 27017
    documentdb_database: str = "mcp_registry"
    documentdb_username: str | None = None
    documentdb_password: str | None = None
    documentdb_use_tls: bool = True
    documentdb_tls_ca_file: str = "/app/certs/global-bundle.pem"
    documentdb_use_iam: bool = False
    documentdb_replica_set: str | None = None
    documentdb_read_preference: str = "secondaryPreferred"
    documentdb_direct_connection: bool = False  # Set to True only for single-node MongoDB (tests)

    # Full MongoDB connection URI override. When set, bypasses host/port/user/password
    # assembly and is passed verbatim to the MongoDB client. Required for MongoDB Atlas
    # (mongodb+srv://...) and any externally-managed MongoDB where the caller wants to
    # own the full URI (replica sets, TLS params, retryWrites, etc.).
    mongodb_connection_string: str | None = None

    # DocumentDB Namespace (for multi-tenancy support)
    documentdb_namespace: str = "default"

    # Rate limiting (issue #295). Application-level, identity/group/target-aware
    # limits enforced at the auth-server /validate hop. Mirrored here for the
    # registry-side admin API and the System Config page. Enforcement itself
    # reads these from the auth-server module-level constants.
    rate_limiting_enabled: bool = Field(
        default=False,
        description="Master switch for application-level rate limiting.",
    )
    rate_limit_backend: str = Field(
        default="documentdb",
        description="Rate-limit counter backend (only 'documentdb' is implemented in v1).",
    )
    rate_limit_fail_open: bool = Field(
        default=True,
        description="Global fail-open on rate-limit backend error (per-limit fail_closed overrides).",
    )
    rate_limit_quarantine_fail_closed: bool = Field(
        default=False,
        description=(
            "Deny (fail closed) on a backend error reading quarantine membership, "
            "instead of the default fail-open. Best-effort quarantine, not breach "
            "containment; pair with IdP credential revocation."
        ),
    )
    rate_limit_definitions_cache_ttl_seconds: int = Field(
        default=30,
        ge=1,
        description="In-process cache TTL (seconds) for rate-limit definition reads.",
    )
    rate_limit_backend_timeout_ms: int = Field(
        default=250,
        ge=1,
        description="Hard per-op timeout (ms) for each rate-limit counter operation.",
    )
    # Lockout safeguard: minimum per-minute limit a GROUP definition may set for a
    # human user / an agent, enforced at config time on short windows (<= 60s). A
    # group definition below its caller-type floor is REJECTED. Config-only (no API
    # to read/reset), so an operator cannot accidentally throttle interactive users
    # into a lockout. A group that wants a tighter cap must set exactly the floor.
    rate_limit_user_floor_per_min: int = Field(
        default=20,
        ge=1,
        description="Minimum per-minute user limit a group may set (short windows). Config-only.",
    )
    rate_limit_agent_floor_per_min: int = Field(
        default=10,
        ge=1,
        description="Minimum per-minute agent limit a group may set (short windows). Config-only.",
    )

    # Agent batch API (issue #956)
    batch_max_operations_per_job: int = Field(
        default=1000,
        ge=1,
        description="Maximum number of items allowed in a single agent batch submission.",
    )
    batch_max_concurrent_jobs_per_user: int = Field(
        default=3,
        ge=1,
        description="Maximum number of active (queued or running) batch jobs per submitter.",
    )
    batch_job_retention_days: int = Field(
        default=7,
        ge=1,
        description="Retention window for agent batch jobs in MongoDB (TTL index on updated_at).",
    )
    batch_worker_poll_interval_seconds: float = Field(
        default=1.0,
        gt=0,
        description="How often the batch worker polls MongoDB for queued jobs.",
    )
    batch_worker_enabled: bool = Field(
        default=True,
        description=(
            "Enable the in-process agent batch worker loop. Lease-based claiming "
            "makes multi-worker operation safe: any number of replicas may run "
            "with this true and cooperatively drain the queue."
        ),
    )
    batch_worker_lease_ttl_seconds: float = Field(
        default=60.0,
        gt=0,
        description=(
            "How long a claimed batch job stays owned before its lease expires "
            "and another worker may reclaim it. Must exceed the worst-case time "
            "between lease renewals (slowest single item + heartbeat interval + "
            "clock-skew slack), or a slow-but-healthy worker risks having its job "
            "reclaimed and processed concurrently."
        ),
    )
    batch_worker_lease_heartbeat_seconds: float = Field(
        default=15.0,
        gt=0,
        description=(
            "Interval at which a worker renews the lease on its in-flight job. "
            "Should be comfortably below batch_worker_lease_ttl_seconds (a common "
            "shape is TTL = 3-4x the heartbeat) so a renewal is never missed by a "
            "healthy worker."
        ),
    )
    batch_max_request_bytes: int = Field(
        default=4 * 1024 * 1024,
        ge=1024,
        description="Maximum request body size (bytes) accepted by POST /api/agents/batch.",
    )

    # Container paths - adjust for local development
    container_app_dir: Path = Path("/app")
    container_registry_dir: Path = Path("/app/registry")
    container_log_dir: Path = Path("/app/logs")

    # Local development mode detection
    @property
    def is_local_dev(self) -> bool:
        """Check if running in local development mode."""
        return not Path("/app").exists()

    def _registry_url_is_loopback(self) -> bool:
        """Return True when ``registry_url`` points at a loopback host.

        Used to gate auto-trust of loopback CORS dev origins so a production
        host that merely lacks the container ``/app`` directory does not widen
        its CORS policy. Fails closed: an unparseable URL returns False.
        """
        try:
            host = urlparse(self.registry_url).hostname
        except ValueError:
            return False
        if not host:
            return False
        host = host.lower()
        return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")

    @property
    def trusted_external_hosts_set(self) -> set[str]:
        """Resolve the allowlist of Host header values trusted for external URLs.

        The set is the union of:

        1. Explicit operator-configured hosts from ``TRUSTED_EXTERNAL_HOSTS``
           (comma-separated), normalized to lower-case. Each entry may be a bare
           host (``app.example.com``) or ``host:port``.
        2. The host (and ``host:port``) derived from ``registry_url`` so the app
           always trusts its own configured external hostname.
        3. Loopback dev hosts, but only for a genuine local-dev stack (mirrors
           the CORS resolver so local development is not broken).

        Comparison against an inbound Host header should be case-insensitive
        (Host headers are). Fails closed: an unparseable configured value is
        dropped rather than widening the allowlist.

        Returns:
            Lower-cased set of trusted host / host:port strings.
        """
        hosts: set[str] = set()

        for raw in self.trusted_external_hosts.split(","):
            candidate = raw.strip().lower()
            if candidate:
                hosts.add(candidate)

        try:
            parsed = urlparse(self.registry_url)
            if parsed.hostname:
                hosts.add(parsed.hostname.lower())
                if parsed.port:
                    hosts.add(f"{parsed.hostname.lower()}:{parsed.port}")
                elif parsed.netloc:
                    hosts.add(parsed.netloc.lower())
        except ValueError:
            logger.warning("Could not parse registry_url for trusted-host allowlist")

        if self.is_local_dev and self._registry_url_is_loopback():
            hosts.update(
                {
                    "localhost",
                    "127.0.0.1",
                    "localhost:7860",
                    "localhost:8000",
                    "127.0.0.1:7860",
                    "127.0.0.1:8000",
                }
            )

        return hosts

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        """Resolve the effective CORS allowlist of exact origins.

        The list is the union of:

        1. Explicit operator-configured origins from ``CORS_ALLOWED_ORIGINS``
           (comma-separated), each validated to be a well-formed origin
           (``scheme://host[:port]`` with an http/https scheme, no path, query,
           fragment, or wildcard). Malformed entries are dropped with a warning
           rather than silently widening the policy.
        2. The registry's own external origin derived from ``registry_url``
           (so the app can always talk to itself).
        3. The loopback dev origins in :data:`LOCAL_DEV_CORS_ORIGINS`, but only
           when running against a loopback registry (a genuine local-dev stack).

        There is intentionally no wildcard or regex fallback. If nothing is
        configured and we are not in local dev, the result is either just the
        registry's own origin or an empty list, meaning cross-origin requests
        from third parties are denied (fail closed).

        Returns:
            De-duplicated list of exact origin strings, order-stable.
        """
        origins: list[str] = []

        for raw in self.cors_allowed_origins.split(","):
            candidate = raw.strip()
            if not candidate:
                continue
            normalized = _normalize_cors_origin(candidate)
            if normalized is None:
                logger.warning(
                    "Ignoring invalid CORS origin %r in CORS_ALLOWED_ORIGINS; "
                    "expected an exact origin like https://app.example.com",
                    candidate,
                )
                continue
            origins.append(normalized)

        self_origin = _normalize_cors_origin(self.registry_url)
        if self_origin is not None:
            origins.append(self_origin)

        # Auto-trust loopback dev-server origins ONLY for a genuine local-dev
        # stack. is_local_dev alone is a filesystem heuristic (no /app dir) that
        # is also true on bare-metal / custom-image hosts, so we additionally
        # require the registry itself to be reachable at a loopback host. This
        # prevents a production host that merely lacks /app from silently
        # trusting http://localhost:* origins (fail closed).
        if self.is_local_dev and self._registry_url_is_loopback():
            origins.extend(LOCAL_DEV_CORS_ORIGINS)

        # De-duplicate while preserving insertion order.
        seen: set[str] = set()
        deduped: list[str] = []
        for origin in origins:
            if origin not in seen:
                seen.add(origin)
                deduped.append(origin)
        return deduped

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Reject a missing, too-short, or well-known SECRET_KEY at startup so the
        # registry can never run with a forgeable signing key. Store the
        # validated (whitespace-stripped) value so the registry and auth_server
        # derive an identical signing key from the same environment variable.
        self.secret_key = validate_secret_key(self.secret_key)
        # Strip surrounding whitespace first, like SECRET_KEY: HTTP drops leading and
        # trailing whitespace from the header nginx sends, so an unstripped value
        # would never match. Registry and auth_server share this Settings class, so
        # both compare and render the same stripped value.
        self.auth_server_nginx_marker_secret = self.auth_server_nginx_marker_secret.strip()
        if not self.auth_server_nginx_marker_secret:
            raise RuntimeError(
                "AUTH_SERVER_NGINX_MARKER_SECRET environment variable is required. "
                "Set it to a strong random value (at least 32 bytes), identical across all "
                "auth_server and registry replicas (see chart values.yaml). nginx sends it on "
                "every /validate call, and the auth_server refuses to mint internal tokens "
                "without a match, so a direct :8888 /validate call cannot obtain one."
            )
        if len(self.auth_server_nginx_marker_secret.encode()) < 32:
            raise RuntimeError(
                "AUTH_SERVER_NGINX_MARKER_SECRET must be at least 32 bytes long. Set it to a "
                "strong random value at least 32 bytes long, identical across all auth_server "
                "and registry replicas (see chart values.yaml)."
            )
        if not all("!" <= ch <= "~" and ch != "$" for ch in self.auth_server_nginx_marker_secret):
            # The registry renders the marker into a quoted nginx string and nginx
            # sends it as a header. A `$` always starts an nginx variable, and
            # whitespace or control characters do not survive the header round
            # trip. A non-ASCII value makes `secrets.compare_digest` raise on every
            # comparison. Either way every internal-token mint (every registry API
            # request) would fail without a startup error, so only printable ASCII
            # other than `$` is accepted.
            raise RuntimeError(
                "AUTH_SERVER_NGINX_MARKER_SECRET must contain only printable ASCII "
                "characters other than '$' (no spaces): it is rendered into the nginx config "
                "and sent as a header. Generate it with "
                "`python3 -c 'import secrets; print(secrets.token_hex(32))'`."
            )
        self.egress_credential_encryption_key = self._validate_credential_encryption_key(
            self.egress_credential_encryption_key
        )
        self._validate_egress_auth_config()
        self._validate_openapi_mcp_config()
        self._validate_embeddings_extra_header_slots()
        self._validate_embeddings_model_name()
        # The auth server reads these same fields, so both services set and read
        # the session cookie under one name, and both refuse to start with a
        # __Host- prefix browsers would reject.
        check_host_prefix_settings(
            self.session_cookie_host_prefix,
            self.session_cookie_secure,
            self.session_cookie_domain,
        )
        self.session_cookie_name = check_session_cookie_name(self.session_cookie_name)
        if not self.session_cookie_secure:
            # SESSION_COOKIE_SECURE alone decides Secure on HTTPS. A deployment that
            # copied an old example with "false" would otherwise lose Secure without a
            # trace, so say it at every start of both services.
            logging.getLogger(__name__).warning(
                "SESSION_COOKIE_SECURE is false: the session cookie is sent without the "
                "Secure attribute even over HTTPS. Set SESSION_COOKIE_SECURE=true for any "
                "deployment reachable over HTTPS; plain-HTTP development needs no change, "
                "because the cookie is never Secure on plain HTTP."
            )

    @property
    def session_cookie_effective_name(self) -> str:
        """The name both services set and read the session cookie under.

        ``SESSION_COOKIE_NAME``, with ``__Host-`` in front when
        ``SESSION_COOKIE_HOST_PREFIX`` is true.
        """
        return effective_session_cookie_name(
            self.session_cookie_name,
            self.session_cookie_host_prefix,
        )

    @property
    def session_cookie_signing_salt(self) -> str | None:
        """The salt both services sign and check the session cookie value with.

        None (the serializer's default) with ``SESSION_COOKIE_HOST_PREFIX``
        off; with it on, a salt naming the effective cookie name, so a value
        signed for another name is refused.
        """
        return session_cookie_signing_salt(
            self.session_cookie_effective_name,
            self.session_cookie_host_prefix,
        )

    def _raw_embeddings_extra_header_slots(self) -> list[tuple[int, str]]:
        """Return (slot number, stripped value) for every populated header slot."""
        populated: list[tuple[int, str]] = []
        for index in range(1, MAX_EMBEDDINGS_EXTRA_HEADERS + 1):
            raw = getattr(self, f"embeddings_extra_header_{index}", "") or ""
            if raw.strip():
                populated.append((index, raw.strip()))
        return populated

    def _validate_embeddings_model_name(self) -> None:
        """Reject a remote embeddings model name no adapter can serve, at startup.

        Without this, an unsupported name (for example a cohere/ or voyage/ model
        LiteLLM used to accept, issue #1826) only fails on the first embedding call
        and search silently degrades to keyword-only. raw_array posts to
        EMBEDDINGS_API_BASE whatever the prefix, so it is not checked.

        Raises:
            ValueError: If the provider is the remote one and the model name has no
                supported prefix. The message names the replacement.
        """
        if self.embeddings_provider.lower() != "litellm":
            return
        if self.embeddings_response_format.lower() == "raw_array":
            return
        resolve_remote_model(self.embeddings_model_name)

    def _validate_embeddings_extra_header_slots(self) -> None:
        """Validate every populated EMBEDDINGS_EXTRA_HEADER_<N> slot.

        Runs in __init__ rather than as a @field_validator because a field
        validator sees one slot at a time and cannot detect the same header name
        set in two slots. Fails at process start rather than on the first
        embedding call: a bad header breaks every search query, so a loud
        startup failure beats a 400 from the endpoint discovered hours later.

        Raises:
            ValueError: If a slot is malformed, names a registry-managed header,
                or repeats a header name already set in another slot.
        """
        seen: dict[str, int] = {}
        for index, raw in self._raw_embeddings_extra_header_slots():
            env_name = f"EMBEDDINGS_EXTRA_HEADER_{index}"
            if ":" not in raw:
                raise ValueError(
                    f"{env_name} must be in 'Name: value' form, e.g. "
                    "'X-Tenant-Id: research'. Got a value with no colon."
                )
            name, _, value = raw.partition(":")
            name = name.strip()
            value = value.strip()
            validate_header_name(name, context=env_name)
            validate_header_value(value, context=env_name)

            lower_name = name.lower()
            if lower_name in REGISTRY_MANAGED_EMBEDDINGS_HEADERS:
                raise ValueError(
                    f"{env_name} cannot set '{name}': the registry manages this "
                    "header. For a credential use EMBEDDINGS_API_KEY or "
                    "EMBEDDINGS_AUTH_MODE=idp."
                )
            if lower_name in seen:
                raise ValueError(
                    f"{env_name} sets header '{name}', already set by "
                    f"EMBEDDINGS_EXTRA_HEADER_{seen[lower_name]}. Remove one."
                )
            seen[lower_name] = index

    @property
    def embeddings_extra_headers(self) -> dict[str, str]:
        """Collapse the EMBEDDINGS_EXTRA_HEADER_<N> slots into a header map.

        Slots may be sparse: setting only _3 is valid. Blank slots are skipped
        rather than treated as the end of the list, so a gap cannot silently
        drop the headers after it. Splits on the first colon only, so a value
        containing a colon (a URL, a timestamp) survives intact. Validation
        already ran in __init__, so this does not re-check.
        """
        headers: dict[str, str] = {}
        for _index, raw in self._raw_embeddings_extra_header_slots():
            name, _, value = raw.partition(":")
            headers[name.strip()] = value.strip()
        return headers

    @staticmethod
    def _validate_credential_encryption_key(value: str | None) -> str:
        """Validate + normalize EGRESS_CREDENTIAL_ENCRYPTION_KEY without leaking it.

        Runs in __init__ (not a @field_validator) deliberately: a pydantic
        ValidationError echoes the offending ``input_value`` in its message, which
        would print this secret. A plain ValueError raised here carries only our
        message, so the key material never reaches logs/exceptions.

        Empty/None -> "" (feature disabled, legacy plaintext). A set value must be
        >= 32 bytes and not a known placeholder, since it is HKDF input keying
        material for per-user AES-256-GCM egress-credential encryption.
        """
        if not value or not value.strip():
            return ""
        stripped = value.strip()
        if len(stripped.encode("utf-8")) < 32:
            raise ValueError(
                "EGRESS_CREDENTIAL_ENCRYPTION_KEY must be at least 32 bytes. Generate a "
                'high-entropy value with `python3 -c "import secrets; '
                'print(secrets.token_urlsafe(32))"` and keep it outside the secret-store '
                "trust boundary it protects."
            )
        normalized = stripped.lower()
        if any(
            marker in normalized
            for marker in ("change-me", "changeme", "change-this", "changethis", "placeholder")
        ):
            raise ValueError(
                "EGRESS_CREDENTIAL_ENCRYPTION_KEY is set to a known-weak/placeholder value. "
                'Set it to a unique, high-entropy secret (e.g. `python3 -c "import secrets; '
                'print(secrets.token_urlsafe(32))"`).'
            )
        return stripped

    def _validate_openapi_mcp_config(self) -> None:
        """URL checks for OpenAPI MCP servers. Runs only when the feature is on.

        The auth server shares this class and also sets OPENAPI_MCP_ENABLED (its
        mcp-proxy hop reaches the container for per-user credentials), but it
        must never hold the sync secret. So the secret is checked in
        apply_openapi_mcp_mode_gate, which only the registry runs.
        """
        if not self.openapi_mcp_enabled:
            return
        parsed = urlparse(self.openapi_mcp_internal_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError(
                "OPENAPI_MCP_INTERNAL_URL must be an http or https origin with a host and "
                f"no path, query, fragment or credentials (for example "
                f"http://openapi-mcp:9876); got {self.openapi_mcp_internal_url!r}."
            )
        try:
            ipaddress.ip_address(parsed.hostname)
        except ValueError:
            pass
        else:
            raise ValueError(
                "OPENAPI_MCP_INTERNAL_URL must name the container by hostname, not an IP "
                "address: the SSRF guard reserves that hostname for OpenAPI MCP servers."
            )
        self.openapi_mcp_internal_url = self.openapi_mcp_internal_url.rstrip("/")

    def _validate_egress_auth_config(self) -> None:
        """Cross-field startup checks for the egress credential vault.

        Single-field validators can't see siblings, so these live here:
        - L0: the refresh lease lock is Mongo-only, so the vault requires a
          Mongo-family storage_backend (the default 'file' backend has no lock
          home -> would silently drop cross-replica single-flight refresh).
        - a public callback base URL is required to build the redirect_uri.

        The nginx marker secret is required unconditionally (in __init__), not
        just for egress, since it guards all internal-token minting.
        """
        if self.egress_obo_cache_enabled:
            if not self.egress_auth_enabled:
                raise ValueError(
                    "EGRESS_OBO_CACHE_ENABLED=true requires EGRESS_AUTH_ENABLED=true "
                    "(the cache only applies to obo_exchange servers)."
                )
            if self.egress_obo_cache_expiry_skew_seconds >= self.egress_obo_cache_max_ttl_seconds:
                raise ValueError(
                    "EGRESS_OBO_CACHE_EXPIRY_SKEW_SECONDS "
                    f"({self.egress_obo_cache_expiry_skew_seconds}) must be < "
                    "EGRESS_OBO_CACHE_MAX_TTL_SECONDS "
                    f"({self.egress_obo_cache_max_ttl_seconds}); otherwise every "
                    "cached token is born expired."
                )
            if self.secret_store_backend not in ("openbao", "secrets-manager"):
                raise ValueError(
                    "EGRESS_OBO_CACHE_ENABLED=true requires SECRET_STORE_BACKEND to be "
                    f"'openbao' or 'secrets-manager'; got {self.secret_store_backend!r}."
                )
            if self.secret_store_backend == "openbao" and self.openbao_auth_method != "kubernetes":  # nosec B105 - backend name comparison, not a secret  # pragma: allowlist secret
                import logging as _logging

                _logging.getLogger(__name__).warning(
                    "EGRESS_OBO_CACHE_ENABLED=true with OPENBAO_AUTH_METHOD=%r: the "
                    "OBO cache is NOT confined to the obo-cache namespace by a scoped "
                    "kubernetes-auth role. Use OPENBAO_AUTH_METHOD=kubernetes (the "
                    "auth-server-obo-cache role), or scope the OpenBao token's own policy "
                    "to the obo-cache path.",
                    self.openbao_auth_method,
                )
            if self.auth_provider not in ("entra", "keycloak"):
                import logging as _logging

                _logging.getLogger(__name__).warning(
                    "EGRESS_OBO_CACHE_ENABLED=true but auth_provider=%r has no OBO "
                    "token-exchange path; the cache will never populate.",
                    self.auth_provider,
                )

        if not self.egress_auth_enabled:
            return

        if self.storage_backend not in MONGODB_BACKENDS:
            raise ValueError(
                f"EGRESS_AUTH_ENABLED=true requires a Mongo-family STORAGE_BACKEND "
                f"(one of: {', '.join(sorted(MONGODB_BACKENDS))}); got "
                f"{self.storage_backend!r}."
            )

        if not self.egress_oauth_callback_base_url and not self.registry_url:
            raise ValueError(
                "EGRESS_AUTH_ENABLED=true requires EGRESS_OAUTH_CALLBACK_BASE_URL "
                "(the public base URL for {base}/oauth2/egress/callback), or a "
                "REGISTRY_URL to derive it from; neither is set."
            )

    @property
    def egress_oauth_callback_base(self) -> str:
        """Resolved public base URL for the egress OAuth callback.

        Explicit egress_oauth_callback_base_url wins; otherwise fall back to
        registry_url (the callback is served by the same host through nginx).
        Both empty is rejected at startup by _validate_egress_auth_config when
        egress is enabled, so a non-empty value is guaranteed there.
        """
        return self.egress_oauth_callback_base_url or self.registry_url

    @property
    def embeddings_model_dir(self) -> Path:
        if self.is_local_dev:
            return Path.cwd() / "registry" / "models" / self.embeddings_model_name
        return self.container_registry_dir / "models" / self.embeddings_model_name

    @property
    def servers_dir(self) -> Path:
        if self.is_local_dev:
            return Path.cwd() / "registry" / "servers"
        return self.container_registry_dir / "servers"

    @property
    def static_dir(self) -> Path:
        if self.is_local_dev:
            return Path.cwd() / "registry" / "static"
        return self.container_registry_dir / "static"

    @property
    def templates_dir(self) -> Path:
        if self.is_local_dev:
            return Path.cwd() / "registry" / "templates"
        return self.container_registry_dir / "templates"

    @property
    def branding_dir(self) -> Path:
        """Resolve the UI branding folder.

        Resolution order: UI_BRANDING_DIR when set, else ./branding in local
        dev mode, else /app/branding in the container.
        """
        if self.ui_branding_dir:
            return Path(self.ui_branding_dir)
        if self.is_local_dev:
            return Path.cwd() / "branding"
        return self.container_app_dir / "branding"

    @property
    def nginx_config_path(self) -> Path:
        return Path("/etc/nginx/conf.d/nginx_rev_proxy.conf")

    @property
    def state_file_path(self) -> Path:
        return self.servers_dir / "server_state.json"

    @property
    def log_dir(self) -> Path:
        """Resolve the directory where application .log files are written.

        Resolution order:
        1. APP_LOG_DIR override (if set) - used verbatim.
        2. ./logs in local dev (when /app does not exist).
        3. /var/log/containers/ai-registry in containers (issue #987).

        Note: this is for the Python application logs (registry.log,
        auth-server.log, ai-registry-tools.log). Audit logs still use
        container_log_dir via the audit_log_path property and are not
        affected by this setting.
        """
        if self.app_log_dir:
            return Path(self.app_log_dir)
        if self.is_local_dev:
            return Path.cwd() / "logs"
        return Path("/var/log/containers/ai-registry")

    @property
    def log_file_path(self) -> Path:
        """Resolve the full path to this service's .log file.

        Kept for backwards compatibility with callers that import log_file_path
        directly; most code should call setup_logging(service_name=...) instead,
        which computes the same path via log_dir.
        """
        return self.log_dir / "registry.log"

    @property
    def dotenv_path(self) -> Path:
        if self.is_local_dev:
            return Path.cwd() / ".env"
        return self.container_registry_dir / ".env"

    @property
    def agents_dir(self) -> Path:
        """Directory for agent card storage."""
        if self.is_local_dev:
            return Path.cwd() / "registry" / "agents"
        return self.container_registry_dir / "agents"

    @property
    def agent_state_file_path(self) -> Path:
        """Path to agent state file (enabled/disabled tracking)."""
        return self.agents_dir / "agent_state.json"

    @property
    def peers_dir(self) -> Path:
        """Directory for peer federation config storage."""
        home_dir = Path.home()
        return home_dir / "mcp-gateway" / "peers"

    @property
    def peer_sync_state_file_path(self) -> Path:
        """Path to peer sync state file."""
        home_dir = Path.home()
        return home_dir / "mcp-gateway" / "peer_sync_state.json"

    @property
    def audit_log_path(self) -> Path:
        """Get audit log directory based on environment."""
        if self.is_local_dev:
            return Path.cwd() / self.audit_log_dir
        return self.container_log_dir / "audit"

    @property
    def data_dir(self) -> Path:
        """Get data directory for persistent storage (telemetry ID, etc.)."""
        if self.is_local_dev:
            return Path.cwd() / "registry" / "data"
        return self.container_registry_dir / "data"


class EmbeddingConfig:
    """Helper class for embedding configuration and metadata generation."""

    def __init__(self, settings_instance: Settings):
        self.settings = settings_instance

    @property
    def model_family(self) -> str:
        """Extract model family from model name.

        Examples:
            - "openai/text-embedding-ada-002" -> "openai"
            - "all-MiniLM-L6-v2" -> "sentence-transformers"
            - "amazon.titan-embed-text-v2:0" -> "amazon-bedrock"
        """
        model_name = self.settings.embeddings_model_name

        if "/" in model_name:
            # Format: "provider/model-name"
            return model_name.split("/")[0]
        elif "amazon." in model_name or "titan" in model_name.lower():
            return "amazon-bedrock"
        elif self.settings.embeddings_provider == "litellm":
            return "litellm"
        else:
            return self.settings.embeddings_provider

    @property
    def index_name(self) -> str:
        """Generate dimension-specific collection/index name.

        Returns index name in format: mcp-embeddings-{dimensions}-{namespace}
        Example: mcp-embeddings-1536-default
        """
        base_name = "mcp-embeddings"
        dimensions = self.settings.embeddings_model_dimensions
        namespace = self.settings.documentdb_namespace

        # Replace base name with dimension-specific name
        return f"{base_name}-{dimensions}-{namespace}"

    def get_embedding_metadata(self) -> dict:
        """Generate embedding metadata for document storage.

        Returns:
            Dictionary with embedding metadata including:
            - provider: Embedding provider (e.g., "litellm", "sentence-transformers")
            - model: Full model name
            - model_family: Extracted model family
            - dimensions: Embedding dimension count
            - version: Model version (extracted if available, else "v1")
            - created_at: Current timestamp in ISO format
            - indexing_strategy: Search strategy (currently "hybrid")
        """
        from datetime import datetime

        model_name = self.settings.embeddings_model_name

        # Extract version if present in model name
        version = "v1"
        if "v2" in model_name.lower():
            version = "v2"
        elif "v3" in model_name.lower():
            version = "v3"
        elif "ada-002" in model_name:
            version = "ada-002"

        return {
            "provider": self.settings.embeddings_provider,
            "model": model_name,
            "model_family": self.model_family,
            "dimensions": self.settings.embeddings_model_dimensions,
            "version": version,
            "created_at": datetime.now(UTC).isoformat(),
            "indexing_strategy": "hybrid",
        }


logger = logging.getLogger(__name__)


def _validate_mode_combination(
    deployment_mode: DeploymentMode, registry_mode: RegistryMode
) -> tuple[DeploymentMode, RegistryMode, bool]:
    """
    Validate and potentially correct deployment/registry mode combination.

    Args:
        deployment_mode: Current deployment mode setting
        registry_mode: Current registry mode setting

    Returns:
        Tuple of (corrected_deployment_mode, corrected_registry_mode, was_corrected)
    """
    # Invalid: with-gateway + skills-only
    # Skills don't need gateway, auto-convert to registry-only
    if deployment_mode == DeploymentMode.WITH_GATEWAY and registry_mode == RegistryMode.SKILLS_ONLY:
        return (DeploymentMode.REGISTRY_ONLY, RegistryMode.SKILLS_ONLY, True)

    return (deployment_mode, registry_mode, False)


def _validate_openapi_mcp_sync_secret(
    settings_instance: "Settings",
) -> None:
    """Fail startup on a missing or weak sync secret, or one equal to SECRET_KEY. Registry only."""
    secret = validate_signing_secret(
        settings_instance.openapi_mcp_sync_secret, "OPENAPI_MCP_SYNC_SECRET"
    )
    if secret == settings_instance.secret_key:
        raise ValueError(
            "OPENAPI_MCP_SYNC_SECRET must differ from SECRET_KEY: the openapi-mcp "
            "container holds the sync secret and must never hold the master key."
        )
    object.__setattr__(settings_instance, "openapi_mcp_sync_secret", secret)


def apply_openapi_mcp_mode_gate(
    settings_instance: "Settings",
) -> bool:
    """Turn OpenAPI MCP servers off when the deployment cannot serve them.

    The feature needs the gateway (nginx routes agent traffic to the container)
    and a registry mode that includes MCP servers. Uses the corrected mode
    combination, because router registration runs before the lifespan applies
    the correction.

    Returns:
        True when the feature stays on, False when it is off.
    """
    if not settings_instance.openapi_mcp_enabled:
        return False
    deployment_mode, registry_mode, _ = _validate_mode_combination(
        settings_instance.deployment_mode, settings_instance.registry_mode
    )
    reason = None
    if deployment_mode == DeploymentMode.REGISTRY_ONLY:
        reason = "DEPLOYMENT_MODE is registry-only, so no gateway routes to the container"
    elif registry_mode not in (RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY):
        reason = f"REGISTRY_MODE={registry_mode.value} turns MCP servers off"
    if reason is None:
        _validate_openapi_mcp_sync_secret(settings_instance)
        return True
    logger.warning(f"OPENAPI_MCP_ENABLED=true ignored: {reason}. OpenAPI MCP servers are off.")
    object.__setattr__(settings_instance, "openapi_mcp_enabled", False)
    return False


def _print_config_warning_banner(
    original_deployment: DeploymentMode,
    original_registry: RegistryMode,
    corrected_deployment: DeploymentMode,
    corrected_registry: RegistryMode,
) -> None:
    """Print conspicuous warning banner for invalid configuration."""
    banner = f"""
================================================================================
WARNING: Invalid configuration detected!

DEPLOYMENT_MODE={original_deployment.value} is incompatible with REGISTRY_MODE={original_registry.value}
Skills do not require gateway integration.

Auto-converting to:
  DEPLOYMENT_MODE={corrected_deployment.value}
  REGISTRY_MODE={corrected_registry.value}
================================================================================
"""
    logger.warning(banner)
    print(banner)


def print_a2a_reverse_proxy_mode_banner(s: Settings) -> None:
    """Loudly warn when A2A reverse-proxy is enabled but force-disabled by mode.

    In registry-only mode there is no gateway to proxy through, so agent routing
    is disabled even when A2A_REVERSE_PROXY_ENABLED=true. Operators who set the
    flag expecting routing must be told plainly that it is inert here (and that
    agent url == proxy_pass_url, i.e. no gateway rewrite).
    """
    if not s.a2a_reverse_proxy_enabled:
        return
    if s.a2a_reverse_proxy_effective:
        return
    banner = f"""
================================================================================
WARNING: A2A_REVERSE_PROXY_ENABLED=true but DEPLOYMENT_MODE={s.deployment_mode.value}.

A2A agent reverse-proxy routing requires with-gateway mode. In registry-only
mode there is no gateway to proxy through, so agent routing is DISABLED:
  - no /agent/* nginx location blocks are generated
  - registered agents keep url == proxy_pass_url (no gateway rewrite)
  - /agent/* paths return the registry-only 503

Set DEPLOYMENT_MODE=with-gateway to actually enable A2A reverse-proxy routing.
================================================================================
"""
    logger.warning(banner)
    print(banner)


def print_embeddings_extra_headers_inert_banner(s: Settings) -> None:
    """Loudly warn when EMBEDDINGS_EXTRA_HEADER_<N> slots are set but never sent.

    Only the 'litellm' provider makes an HTTP request. 'sentence-transformers'
    runs the model in-process, so there is no request to attach headers to. An
    operator who configured headers to reach their endpoint while the provider
    is sentence-transformers has a bigger problem than the headers: embeddings
    are not going to that endpoint at all. Header names and values are left out
    of the banner on purpose; the count shows the slots were read.
    """
    header_count = len(s.embeddings_extra_headers)
    if header_count == 0:
        return
    if s.embeddings_provider.lower() == "litellm":
        return
    banner = f"""
================================================================================
WARNING: EMBEDDINGS_EXTRA_HEADER_<N> is set but will NEVER be sent.

EMBEDDINGS_PROVIDER={s.embeddings_provider} runs the embedding model in-process
and makes no HTTP request, so there is no request to add headers to.
{header_count} configured header(s) are being IGNORED.

This usually means the whole endpoint configuration is inert, not just the
headers: embeddings are being computed locally, not by your endpoint.

Set EMBEDDINGS_PROVIDER=litellm (with EMBEDDINGS_API_BASE) to use your endpoint
and send these headers.
================================================================================
"""
    logger.warning(banner)
    print(banner)


def print_keycloak_registration_upgrade_banner(s: Settings) -> None:
    """Warn Keycloak operators that 1.40.0 changes client registration.

    The next Keycloak setup run (or any Helm upgrade, whose Job reruns setup)
    turns dynamic client registration off by default and disables clients that
    are not kept. Operators who skip the upgrade guide otherwise find their MCP
    clients signed out with no explanation.
    """
    if s.auth_provider.lower() != "keycloak":
        return
    banner = f"""
================================================================================
NOTICE: 1.40.0 changes Keycloak client registration.

The next Keycloak setup run turns Dynamic Client Registration (DCR) OFF by
default and disables every client it does not recognize, including MCP clients
that registered themselves (Claude Code, Cursor, VS Code). On Helm, the
keycloak-configure Job runs setup on every helm upgrade.

Before running setup or upgrading with Helm:
  1. Back up the Keycloak database.
  2. Choose DCR, CIMD, or neither (ENABLE_DCR_CONFIG / ENABLE_CIMD_CONFIG).
  3. Run upgrade-realm-for-dcr.sh --preflight and review the client list.

Step-by-step guide: {KEYCLOAK_UPGRADE_GUIDE}
================================================================================
"""
    logger.warning(banner)
    print(banner)


def log_tab_visibility_warnings(s: Settings) -> None:
    """Log warnings for SHOW_*_TAB parameters that are ineffective given REGISTRY_MODE."""
    mode = s.registry_mode
    checks = [
        (
            s.show_servers_tab,
            "SHOW_SERVERS_TAB",
            mode in (RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY),
        ),
        (
            s.show_agents_tab,
            "SHOW_AGENTS_TAB",
            mode in (RegistryMode.FULL, RegistryMode.AGENTS_ONLY),
        ),
        (
            s.show_skills_tab,
            "SHOW_SKILLS_TAB",
            mode in (RegistryMode.FULL, RegistryMode.SKILLS_ONLY),
        ),
        (
            s.show_virtual_servers_tab,
            "SHOW_VIRTUAL_SERVERS_TAB",
            mode in (RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY),
        ),
    ]
    for show_tab, param_name, mode_enables in checks:
        if show_tab and not mode_enables:
            logger.warning(
                "%s is true but REGISTRY_MODE=%s does not enable this feature; "
                "the tab will remain hidden.",
                param_name,
                mode.value,
            )


# Global settings instance
settings = Settings()

# Global embedding config instance
embedding_config = EmbeddingConfig(settings)
