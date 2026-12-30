"""
Agent Skills data models following agentskills.io specification.

All recommendations incorporated:
- VisibilityEnum for type-safe visibility
- Explicit path field in SkillCard
- HttpUrl validation for URLs
- ToolReference for allowed_tools linking
- CompatibilityRequirement for machine-readable requirements
- Progressive disclosure tier models
- Owner field for access control
- Content versioning fields
"""

import logging
from datetime import UTC, datetime
from enum import Enum
from typing import (
    Any,
    Literal,
)
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationInfo,
    field_validator,
    model_validator,
)

from registry.schemas.proxy_mixin import (
    ProxyableMixin,
    assert_proxy_target_resolvable,
    egress_guard_validator,
)
from registry.utils.metadata_limits import validate_metadata_limits

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    """Return current UTC datetime (timezone-aware)."""
    return datetime.now(UTC)


# Skill names that would collide with a fixed route under /api/skills/.
RESERVED_SKILL_NAMES: frozenset[str] = frozenset({"mcp-manifests"})


# Most tools one skill may store. SKILL_SEARCH_MAX_TOOLS sets how many search returns.
MAX_SKILL_TOOLS: int = 100


class VisibilityEnum(str, Enum):
    """Visibility options for skills."""

    PUBLIC = "public"
    PRIVATE = "private"
    GROUP = "group"


class SkillMetadata(BaseModel):
    """Optional metadata for skills."""

    author: str | None = None
    version: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CompatibilityRequirement(BaseModel):
    """Machine-readable compatibility constraint."""

    type: Literal["product", "tool", "api", "environment"] = Field(
        ..., description="Type of requirement"
    )
    target: str = Field(..., description="Target identifier (e.g., 'claude-code', 'python>=3.10')")
    min_version: str | None = None
    max_version: str | None = None
    required: bool = Field(default=True, description="False = optional enhancement")


class ToolReference(BaseModel):
    """Reference to a tool with optional filtering."""

    tool_name: str = Field(..., description="Tool name (e.g., 'Read', 'Bash')")
    server_path: str | None = Field(
        None, description="MCP server path (e.g., '/servers/claude-tools')"
    )
    version: str | None = None
    capabilities: list[str] = Field(
        default_factory=list, description="Capability filters (e.g., ['git:*'])"
    )


class SkillResource(BaseModel):
    """Reference to a skill resource file."""

    path: str = Field(..., description="Relative path from skill root")
    type: Literal["script", "reference", "asset", "agent"] = Field(...)
    size_bytes: int = Field(default=0)
    description: str | None = None
    language: str | None = Field(None, description="Programming language for scripts")


class SkillResourceManifest(BaseModel):
    """Manifest of available resources for a skill."""

    scripts: list[SkillResource] = Field(default_factory=list)
    references: list[SkillResource] = Field(default_factory=list)
    assets: list[SkillResource] = Field(default_factory=list)
    agents: list[SkillResource] = Field(default_factory=list)


class FileHash(BaseModel):
    """SHA-256 hash for a single file in the skill directory."""

    path: str = Field(..., description="Relative path (e.g. 'SKILL.md' or 'references/arch.md')")
    sha256: str = Field(..., description="Full SHA-256 hex digest of the file content")
    size_bytes: int = Field(default=0, description="File size at hash time")


class ContentIntegrity(BaseModel):
    """Content integrity record computed at registration or refresh.

    Stores per-file SHA-256 hashes and a composite hash derived from all
    individual hashes, enabling drift detection without re-fetching content.
    """

    composite_hash: str = Field(
        ..., description="SHA-256 of the sorted, concatenated per-file hashes"
    )
    file_hashes: list[FileHash] = Field(default_factory=list)
    computed_at: datetime = Field(default_factory=_utc_now)
    drift_detected: bool = Field(
        default=False,
        description="True when a drift check found content differs from this baseline",
    )
    last_drift_check: datetime | None = Field(None, description="When drift was last checked")
    drifted_files: list[str] = Field(
        default_factory=list, description="Paths of files that changed since baseline"
    )
    scan_status: Literal["pending", "passed", "failed", "not_scanned", "reviewed"] | None = Field(
        default=None,
        description=(
            "Security scan state of exactly this baseline. pending: fetched, scan not "
            "finished, content withheld. passed: scanned clean, content served. failed: "
            "the scan found issues, or errored while SECURITY_BLOCK_ON_SCAN_FAILURE is "
            "on, content withheld. not_scanned: scanning is off or the scan errored, "
            "content served. reviewed: failed, then released by an admin after review, "
            "content served. None: recorded before this field existed, content served."
        ),
    )
    scan_reviewed_by: str | None = Field(
        default=None,
        description="Admin who released this baseline after a failed scan",
    )
    scan_reviewed_at: datetime | None = Field(
        default=None,
        description="When an admin released this baseline after a failed scan",
    )
    scan_review_reason: str | None = Field(
        default=None,
        description="Why the admin released this baseline after a failed scan",
    )
    scan_started_at: datetime | None = Field(
        default=None,
        description="When the scan of this baseline started, to spot a scan that never finished",
    )
    skill_md_frontmatter: dict[str, Any] | None = Field(
        default=None,
        description=(
            "SKILL.md frontmatter parsed from the same bytes as the SKILL.md hash, "
            "for the MCP Skills extension. None when the frontmatter is missing, "
            "invalid, ambiguous or too large. Never returned by skill read endpoints."
        ),
    )
    skill_md_frontmatter_problem: str | None = Field(
        default=None,
        description=(
            "Why skill_md_frontmatter is None: a reason key, optionally followed by "
            "': ' and a detail. None when parsing succeeded or was never attempted."
        ),
    )


class SkillCard(ProxyableMixin):
    """Full skill profile following Agent Skills specification.

    Inherits the ``is_proxied`` / ``proxy_target_url`` opt-in from ProxyableMixin.
    A skill has no native backend URL, so proxying one requires an explicit
    ``proxy_target_url`` (enforced by _validate_proxy_target below).
    """

    model_config = ConfigDict(populate_by_name=True)

    # Unique identifier
    id: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        max_length=512,
        description=(
            "Unique identifier for this skill. Any non-empty string "
            "(UUID, ARN, URN, ...). Auto-generated UUID if not supplied."
        ),
    )

    # Explicit path - immutable after creation
    path: str = Field(..., description="Unique skill path (e.g., /skills/pdf-processing)")
    name: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Skill name: lowercase alphanumeric and hyphens only",
    )
    description: str = Field(
        ..., min_length=1, max_length=1024, description="What the skill does and when to use it"
    )

    # URLs with validation
    skill_md_url: HttpUrl = Field(
        ..., description="URL to the SKILL.md file as provided by the user"
    )
    skill_md_raw_url: HttpUrl | None = Field(
        None,
        description="Raw URL for fetching SKILL.md content (auto-translated from skill_md_url)",
    )
    skill_md_content: str | None = Field(
        None,
        description="Inline SKILL.md content for federated skills (stored in DB instead of URL fetch)",
    )
    repository_url: HttpUrl | None = Field(
        None, description="URL to the git repository containing the skill"
    )

    # Skill metadata
    license: str | None = Field(
        None, description="License name or reference to bundled license file"
    )
    compatibility: str | None = Field(
        None, max_length=500, description="Human-readable environment requirements"
    )
    requirements: list[CompatibilityRequirement] = Field(
        default_factory=list, description="Machine-readable compatibility requirements"
    )
    target_agents: list[str] = Field(
        default_factory=list,
        description="Target coding assistants (e.g., ['claude-code', 'cursor'])",
    )
    metadata: SkillMetadata | None = Field(
        None, description="Additional metadata (author, version, etc.)"
    )

    # Tool references
    allowed_tools: list[ToolReference] = Field(
        default_factory=list, description="Tools the skill may use with capabilities"
    )

    # Categorization
    tags: list[str] = Field(default_factory=list, description="Tags for categorization and search")

    # Access control
    visibility: VisibilityEnum = Field(
        default=VisibilityEnum.PUBLIC, description="Visibility scope"
    )
    allowed_groups: list[str] = Field(
        default_factory=list, description="Groups allowed to view (when visibility=group)"
    )
    owner: str | None = Field(None, description="Owner email/username for private visibility")
    owner_id: str | None = Field(
        default=None,
        description=(
            "Identity-provider account id of the user who created the skill. "
            "None for skills created before the field existed, for peer and "
            "catalog copies, and for callers with no account id."
        ),
    )
    owner_provider: str | None = Field(
        default=None,
        description="Login provider that issued owner_id. Display only; never compared.",
    )

    # Source authentication (for private Git repos)
    # Literal keeps the wire-format strings compatible with existing clients
    # while rejecting unsupported schemes at validation time.  Adding a new
    # scheme requires updating both this list and SkillRegistrationRequest.
    auth_scheme: Literal["none", "global_credentials", "bearer", "api_key"] = Field(
        default="none",
        description="Auth scheme for fetching SKILL.md: none, global_credentials, bearer, api_key",
    )
    auth_credential_encrypted: str | None = Field(
        None,
        description="Encrypted credential for SKILL.md fetching",
    )
    auth_header_name: str | None = Field(
        None,
        description="Custom header name for credential (default: Authorization for bearer, PRIVATE-TOKEN for api_key)",
    )
    credential_updated_at: datetime | None = Field(
        None, description="When the credential was last updated"
    )

    # Resource manifest (companion files: references, scripts, agents, assets)
    resource_manifest: SkillResourceManifest | None = Field(
        None, description="Manifest of companion resource files discovered in the skill directory"
    )

    # State
    is_enabled: bool = Field(default=True, description="Whether the skill is enabled")
    registry_name: str = Field(default="local", description="Registry this skill belongs to")
    health_status: Literal["healthy", "unhealthy", "unknown"] = Field(
        default="unknown", description="Health status from last SKILL.md accessibility check"
    )
    last_checked_time: datetime | None = Field(None, description="When health was last checked")

    # Rating
    num_stars: float = Field(default=0.0, ge=0.0, le=5.0, description="Average rating (1-5 stars)")
    rating_details: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of individual user ratings with user and rating fields",
    )

    # Content versioning
    content_version: str | None = Field(None, description="Hash of SKILL.md for cache validation")
    content_updated_at: datetime | None = Field(
        None, description="When SKILL.md content was last updated"
    )

    # Content integrity (full hash of SKILL.md + all resources)
    content_integrity: ContentIntegrity | None = Field(
        None, description="Per-file hashes and composite hash for drift detection"
    )

    # Timestamps
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)

    # Registry Card fields for federation
    status: str = Field(
        default="active",
        description="Lifecycle status (default: active for existing assets)",
    )
    source_created_at: datetime | None = Field(
        None, description="Creation timestamp from federated source"
    )
    source_updated_at: datetime | None = Field(
        None, description="Last update timestamp from federated source"
    )
    external_tags: list[str] = Field(
        default_factory=list, description="Tags from external/federated registries"
    )

    @field_validator("name")
    @classmethod
    def validate_name(
        cls,
        v: str,
    ) -> str:
        """Validate name follows Agent Skills spec."""
        import re

        if not re.match(r"^[a-z0-9]+(-[a-z0-9]+)*$", v):
            raise ValueError(
                "Name must be lowercase alphanumeric with single hyphens, "
                "not starting or ending with hyphen"
            )
        return v

    @field_validator("path")
    @classmethod
    def validate_path(
        cls,
        v: str,
    ) -> str:
        """Validate path format."""
        if not v.startswith("/skills/"):
            raise ValueError("Path must start with /skills/")
        return v

    @field_validator("allowed_tools")
    @classmethod
    def _cap_allowed_tools(
        cls,
        v: list[ToolReference],
        info: ValidationInfo,
    ) -> list[ToolReference]:
        """Keep the first MAX_SKILL_TOOLS. Refusing more would stop a stored skill loading."""
        if len(v) > MAX_SKILL_TOOLS:
            logger.warning(
                "Skill %s has %d allowed_tools; keeping the first %d",
                info.data.get("path"),
                len(v),
                MAX_SKILL_TOOLS,
            )
        return v[:MAX_SKILL_TOOLS]

    @model_validator(mode="after")
    def _validate_proxy_target(self) -> "SkillCard":
        """If proxied, require an explicit proxy_target_url (skills have no native backend).

        Passes only the scalars the check reads (runs on every construction,
        including reads that rebuild the model from a stored doc).
        """
        assert_proxy_target_resolvable(
            "skill",
            {
                "is_proxied": self.is_proxied,
                "proxy_target_url": self.proxy_target_url,
                "proxy_disabled_reason": self.proxy_disabled_reason,
            },
            read_safe=True,  # storage model: reconstructed on read, log-not-raise
        )
        # Derive the read-only client-facing path from type + path (self-healing).
        self.populate_proxy_client_url("skill")
        return self


class SkillInfo(BaseModel):
    """Lightweight skill summary for listings."""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(..., min_length=1, description="Unique identifier for this skill")
    path: str = Field(..., description="Unique skill path")
    name: str
    description: str
    skill_md_url: str
    skill_md_raw_url: str | None = Field(None, description="Raw URL for fetching SKILL.md content")
    repository_url: HttpUrl | None = Field(
        None, description="URL to the git repository containing the skill"
    )
    tags: list[str] = Field(default_factory=list)
    author: str | None = None
    version: str | None = None
    metadata: SkillMetadata | None = None
    compatibility: str | None = None
    target_agents: list[str] = Field(default_factory=list)
    allowed_tools: list[ToolReference] = Field(default_factory=list)
    is_enabled: bool = True
    visibility: VisibilityEnum = VisibilityEnum.PUBLIC
    allowed_groups: list[str] = Field(default_factory=list)
    registry_name: str = "local"
    owner: str | None = Field(
        None, description="Owner email/username for private visibility access control"
    )
    owner_id: str | None = Field(
        default=None,
        description=(
            "Identity-provider account id of the user who created the skill. "
            "None for skills created before the field existed, for peer and "
            "catalog copies, and for callers with no account id."
        ),
    )
    owner_provider: str | None = Field(
        default=None,
        description="Login provider that issued owner_id. Display only; never compared.",
    )
    auth_scheme: Literal["none", "global_credentials", "bearer", "api_key"] = Field(
        default="none",
        description="Auth scheme for fetching SKILL.md: none, global_credentials, bearer, api_key",
    )
    auth_header_name: str | None = Field(
        None,
        description="Custom header name for credential (default: Authorization for bearer, PRIVATE-TOKEN for api_key)",
    )
    num_stars: float = Field(default=0.0, ge=0.0, le=5.0, description="Average rating (1-5 stars)")
    rating_details: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Individual user ratings; included so cards render the rating "
        "widget without a per-card /rating fetch.",
    )
    security_scan: dict[str, Any] | None = Field(
        default=None,
        description="Lightweight scan summary (scan_failed + severity counts) for "
        "the shield icon. None if the skill has not been scanned.",
    )
    health_status: Literal["healthy", "unhealthy", "unknown"] = Field(
        default="unknown", description="Health status from last SKILL.md accessibility check"
    )
    last_checked_time: datetime | None = Field(None, description="When health was last checked")

    # Timestamps
    created_at: datetime | None = Field(None, description="When the skill was registered")
    updated_at: datetime | None = Field(None, description="When the skill was last updated")

    # Registry Card fields for federation
    status: str = Field(
        default="active",
        description="Lifecycle status (default: active for existing assets)",
    )
    source_created_at: datetime | None = Field(
        None, description="Creation timestamp from federated source"
    )
    source_updated_at: datetime | None = Field(
        None, description="Last update timestamp from federated source"
    )
    external_tags: list[str] = Field(
        default_factory=list, description="Tags from external/federated registries"
    )
    # Gateway-proxy opt-in (mirrored from the SkillCard so listings show the badge
    # and the edit modal populates the toggle). proxy_client_url is the read-only,
    # server-derived client path; proxy_target_url is the backend/origin.
    is_proxied: bool = Field(
        default=False,
        description="When true, the skill is served through the gateway generic proxy.",
    )
    proxy_target_url: str | None = Field(
        default=None,
        description="Backend/origin HTTP(S) URL the gateway forwards to (skills require it explicitly).",
    )
    proxy_client_url: str | None = Field(
        default=None,
        description="Read-only, auto-derived client-facing gateway path (/{prefix}/skill/{name}).",
    )


class SkillRegistrationRequest(ProxyableMixin):
    """Request model for skill registration.

    Inherits the ``is_proxied`` / ``proxy_target_url`` opt-in from ProxyableMixin.
    """

    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=1024)
    skill_md_url: HttpUrl = Field(..., description="URL to SKILL.md file")
    repository_url: HttpUrl | None = None
    version: str | None = Field(None, max_length=32, description="Skill version (e.g., 1.0.0)")
    accept_new_content: bool = Field(
        default=False,
        description=(
            "On update only: fetch the skill's SKILL.md and companion files again at "
            "the current URL and record them as the new baseline. The new content is "
            "withheld until a security scan of those exact bytes passes. Ignored on "
            "registration."
        ),
    )
    id: str | None = Field(
        None,
        min_length=1,
        max_length=512,
        description="Optional caller-supplied id (UUID, ARN, ...). Auto-generated if omitted.",
    )
    license: str | None = None
    compatibility: str | None = Field(None, max_length=500)
    requirements: list[CompatibilityRequirement] = Field(default_factory=list)
    target_agents: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] | None = None
    allowed_tools: list[ToolReference] = Field(default_factory=list, max_length=MAX_SKILL_TOOLS)
    tags: list[str] = Field(default_factory=list)
    visibility: VisibilityEnum = Field(default=VisibilityEnum.PUBLIC)
    allowed_groups: list[str] = Field(default_factory=list)
    status: str = Field(
        default="draft",
        description="Lifecycle status (default: draft). Allowed: active, deprecated, draft, beta",
    )
    auth_scheme: Literal["none", "global_credentials", "bearer", "api_key"] = Field(
        default="none",
        description="Auth scheme for fetching SKILL.md from private repos: none, global_credentials, bearer, api_key",
    )
    auth_credential: str | None = Field(
        None,
        description="Credential (token/key) for fetching SKILL.md; encrypted before storage, never persisted in plaintext",
    )
    auth_header_name: str | None = Field(
        None,
        description="Custom header name (default: Authorization for bearer, PRIVATE-TOKEN for api_key)",
    )
    custom_headers: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Plaintext upstream auth headers ([{name, value?, overridable?}, ...]) "
            "presented to the proxied backend when is_proxied is true (e.g. an API "
            "key for an LLM proxied as a skill). Each entry: a value makes it an "
            "operator-injected header; overridable=true lets the CALLER supply or "
            "override it on the request (a value-less overridable entry is a "
            "caller-only passthrough slot). Encrypted into custom_headers_encrypted "
            "at registration; never persisted or echoed in plaintext. Distinct from "
            "auth_credential, which authenticates the SKILL.md FETCH, not the proxy hop."
        ),
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str | None) -> str | None:
        # Delegate to the shared validator so the id rules (non-empty, length,
        # safe charset) never drift from the server route's resolve_asset_id.
        from ..services._asset_id import validate_asset_id

        if v is None:
            return v
        return validate_asset_id(v)

    @field_validator("name")
    @classmethod
    def validate_name(
        cls,
        v: str,
    ) -> str:
        """Validate name follows Agent Skills spec."""
        import re

        if not re.match(r"^[a-z0-9]+(-[a-z0-9]+)*$", v):
            raise ValueError(
                "Name must be lowercase alphanumeric with single hyphens, "
                "not starting or ending with hyphen"
            )
        if v in RESERVED_SKILL_NAMES:
            raise ValueError(f"Name '{v}' is reserved by the skills API; choose another name")
        return v

    @field_validator("proxy_target_url")
    @classmethod
    def _guard_proxy_target_url(cls, v: str | None) -> str | None:
        """API-edge SSRF fast-fail (the mixin no longer raises; storage is read-safe)."""
        return egress_guard_validator(v)

    @model_validator(mode="after")
    def _require_proxy_target(self) -> "SkillRegistrationRequest":
        """API edge: reject is_proxied=true without a target (skills have no fallback)."""
        assert_proxy_target_resolvable(
            "skill",
            {
                "is_proxied": self.is_proxied,
                "proxy_target_url": self.proxy_target_url,
                "proxy_disabled_reason": self.proxy_disabled_reason,
            },
        )  # read_safe defaults False -> raises at the edge
        return self

    @model_validator(mode="after")
    def _cap_metadata(self) -> "SkillRegistrationRequest":
        """Enforce the shared metadata limits on the document that gets stored.

        A skill's flat ``metadata`` is stored wrapped as
        ``{"author", "version", "extra": {...}}``, with an explicit ``version``
        field taking precedence over ``metadata.version`` on registration. The
        wrapper adds bytes and one level of nesting, so the limits are checked
        against that stored shape rather than the flat request (issue #1811).
        """
        validate_metadata_limits(
            skill_metadata_storage_shape(self.metadata, self.version),
            subject="metadata (as stored: author, version and extra)",
        )
        return self


def skill_metadata_storage_shape(
    metadata: dict[str, Any] | None,
    version: str | None = None,
) -> dict[str, Any] | None:
    """Return the skill metadata document as it is persisted.

    Mirrors the conversion in ``skill_service`` (registration) and
    ``skill_routes.update_skill``: ``author`` and ``version`` lift out of the
    flat dict and every other key moves under ``extra``. An explicit
    ``version`` wins over ``metadata["version"]``, as on registration.

    Args:
        metadata: The flat metadata dict from the request, or None.
        version: The request's explicit ``version`` field, if any.

    Returns:
        The stored metadata document, or None when nothing would be stored.
    """
    if not metadata and not version:
        return None
    flat = metadata or {}
    # A plain dict in SkillMetadata's field order rather than SkillMetadata
    # itself: this runs inside a request validator, where a type error on
    # author or version would surface as a confusing nested validation error.
    return {
        "author": flat.get("author"),
        "version": version or flat.get("version"),
        "extra": {k: v for k, v in flat.items() if k not in ("author", "version")},
    }


class SkillSearchResult(BaseModel):
    """Skill search result with relevance score."""

    skill: SkillInfo
    score: float = Field(description="Relevance score 0-1")
    match_context: str | None = Field(None, description="Snippet showing where query matched")
    required_mcp_servers: list[str] = Field(
        default_factory=list, description="MCP servers providing required tools"
    )
    missing_tools: list[str] = Field(
        default_factory=list, description="Tools not available in registry"
    )


class SkillReleaseReviewedRequest(BaseModel):
    """Request model for releasing a skill whose content failed its security scan."""

    reason: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Why the scan findings do not block this content, for the audit log",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "reason": "Both findings are the documented unzip command; reviewed the source."
            }
        }
    )


class ToggleStateRequest(BaseModel):
    """Request model for toggling skill state."""

    enabled: bool = Field(..., description="New enabled state")


# Progressive Disclosure Models


class SkillTier1_Metadata(BaseModel):
    """Tier 1: Always available, ~100 tokens."""

    path: str
    name: str
    description: str
    skill_md_url: str
    skill_md_raw_url: str | None = Field(None, description="Raw URL for fetching SKILL.md content")
    tags: list[str] = Field(default_factory=list)
    compatibility: str | None = None
    target_agents: list[str] = Field(default_factory=list)
    status: str = Field(
        default="active",
        description="Lifecycle status (default: active for existing assets)",
    )


class SkillTier2_Instructions(BaseModel):
    """Tier 2: Loaded when activated, <5000 tokens."""

    skill_md_body: str = Field(..., description="Full SKILL.md content")
    metadata: SkillMetadata | None = None
    allowed_tools: list[ToolReference] = Field(default_factory=list)
    requirements: list[CompatibilityRequirement] = Field(default_factory=list)


class SkillTier3_Resources(BaseModel):
    """Tier 3: Loaded on-demand."""

    available_resources: list[SkillResource] = Field(default_factory=list)


class ToolValidationResult(BaseModel):
    """Result of tool availability validation."""

    all_available: bool
    missing_tools: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)
    mcp_servers_required: list[str] = Field(default_factory=list)


class DiscoveryResponse(BaseModel):
    """Response for coding assistant discovery endpoint."""

    skills: list[SkillTier1_Metadata]
    total_count: int
    page: int = 0
    page_size: int = 100


class SkillMcpManifestFile(BaseModel):
    """One file of a skill as the MCP Skills extension lists it."""

    path: str = Field(
        ...,
        description="Path relative to the skill root, for example 'SKILL.md' or 'scripts/run.py'",
    )
    sha256: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="Lowercase hex SHA-256 of the file's exact bytes",
    )
    size_bytes: int = Field(..., ge=0, description="Length of the file's exact bytes")


class SkillMcpManifest(BaseModel):
    """A skill the caller may read, with everything the Skills extension lists."""

    name: str = Field(..., description="Registry skill name; also the skill:// path")
    path: str = Field(..., description="Registry path, for example '/skills/pdf-tools'")
    frontmatter: dict[str, Any] = Field(
        ...,
        description="SKILL.md frontmatter parsed from the hashed bytes, JSON-compatible",
    )
    files: list[SkillMcpManifestFile] = Field(
        ...,
        description="Every file of the skill, SKILL.md included",
    )


class SkillMcpManifestList(BaseModel):
    """Response for GET /api/skills/mcp-manifests."""

    skills: list[SkillMcpManifest] = Field(default_factory=list)
    skipped_count: int = Field(
        default=0,
        ge=0,
        description="Readable skills left out, for example for a missing or incomplete baseline",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "skills": [
                    {
                        "name": "pdf-tools",
                        "path": "/skills/pdf-tools",
                        "frontmatter": {
                            "name": "pdf-tools",
                            "description": "Fill and extract PDF forms.",
                        },
                        "files": [
                            {"path": "SKILL.md", "sha256": "a" * 64, "size_bytes": 2314},
                            {"path": "scripts/extract.py", "sha256": "b" * 64, "size_bytes": 812},
                        ],
                    }
                ],
                "skipped_count": 1,
            }
        }
    )


class SkillMcpStatus(BaseModel):
    """Whether one skill is served over the MCP Skills extension, and why not."""

    path: str = Field(..., description="Registry path, for example '/skills/pdf-tools'")
    served: bool = Field(..., description="True when skills/list includes the skill for readers")
    reason: str | None = Field(
        default=None,
        description="Why the skill is left out, in words an owner can act on. None when served",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "path": "/skills/pdf-tools",
                "served": False,
                "reason": "The skill has no integrity baseline; run the baseline backfill",
            }
        }
    )
