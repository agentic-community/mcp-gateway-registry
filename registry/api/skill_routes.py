"""
API routes for skill management.

All recommendations implemented:
- Authentication required on all endpoints
- Visibility filtering in list operations
- Path normalization via dependency
- Domain-specific exception handling
- Discovery endpoint for coding assistants
- Resource content served via the /content endpoint
"""

import asyncio
import base64
import logging
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import (
    Annotated,
    Any,
    Literal,
)
from urllib.parse import urlsplit

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    status,
)
from pydantic import BaseModel

from ..audit.context import set_audit_action
from ..auth.asset_permissions import (
    VIEW_ALL_SKILL_CONTENT_DENIED,
    can_view_all,
    user_has_asset_permission,
)
from ..auth.csrf import verify_csrf_token_flexible
from ..auth.dependencies import nginx_proxied_auth
from ..auth.ownership import (
    is_owner,
    is_owner_or_admin,
    owner_fields_for_create,
)
from ..core.config import settings
from ..core.metrics import ASSET_ID_SUPPLIED_TOTAL
from ..exceptions import (
    AssetIdConflictError,
    SkillAlreadyExistsError,
    SkillContentDriftError,
    SkillContentFetchError,
    SkillContentSSRFError,
    SkillContentTooLargeError,
    SkillRefreshInProgressError,
    SkillServiceError,
    SkillUrlValidationError,
    SkillValidationError,
)
from ..schemas.duplicate_check_models import (
    DuplicateCheckResult,
    SkillDuplicateCheckRequest,
)
from ..schemas.skill_models import (
    DiscoveryResponse,
    SkillCard,
    SkillInfo,
    SkillMcpManifestList,
    SkillMcpStatus,
    SkillMetadata,
    SkillRegistrationRequest,
    SkillReleaseReviewedRequest,
    SkillTier1_Metadata,
    ToggleStateRequest,
    ToolValidationResult,
    VisibilityEnum,
)
from ..services.duplicate_check_service import get_duplicate_check_service
from ..services.lifecycle_events import (
    EnforcedStatusError,
    enforce_registration_status,
    fire_scan_complete_event,
    user_can_change_lifecycle_status,
)
from ..services.registration_gate_service import check_registration_gate
from ..services.security_pending import (
    SECURITY_PENDING_TAG,
    tags_after_passing_scan,
)
from ..services.skill_content_scan import scan_fetched_content
from ..services.skill_frontmatter import parse_skill_md_for_display
from ..services.skill_mcp import (
    MCP_FRONTMATTER_FIELDS,
    strip_mcp_frontmatter,
)
from ..services.skill_service import (
    CONTENT_DRIFTED_TAG,
    SCAN_STATUS_FAILED,
    SCAN_STATUS_PENDING,
    SKILL_MD_GONE_STATUSES,
    SkillService,
    _build_skill_fetch_request,
    _decrypt_skill_auth,
    _discover_skill_resources,
    _fetch_authenticated_content,
    get_skill_service,
    verify_served_bytes,
)
from ..services.tool_validation_service import get_tool_validation_service
from ..services.visibility import (
    can_skip_read_visibility,
    redact_proxy_backend_url,
    redact_scan_result_for_non_admin,
)
from ..services.webhook_service import send_registration_webhook
from ..utils.metadata import (
    flatten_metadata_to_text,
    parse_and_validate_metadata_fields,
    project_metadata,
)
from ..utils.path_utils import normalize_skill_path
from ..utils.url_utils import translate_skill_url
from ._rating_rater import rater_for_request

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


class RatingRequest(BaseModel):
    """Request model for rating a skill."""

    rating: int


class UpstreamHeadersUpdateRequest(BaseModel):
    """Body for PATCH /api/skills/{path}/upstream-headers.

    Replaces the skill's ENTIRE upstream custom-header set (rotation semantics,
    like PATCH /servers/{path}/auth-credential replaces the credential). Each
    entry is ``{name, value?, overridable?}`` -- same policy as create. An empty
    list clears all upstream headers. Values are write-only: never echoed back.
    """

    custom_headers: list[dict[str, Any]] = []


router = APIRouter(prefix="/skills", tags=["skills"])

# Fields never returned by skill routes. The two content_integrity fields hold
# SKILL.md frontmatter for the MCP Skills extension; read routes let view_all
# holders through while the content route does not, so only the MCP manifests
# and status routes use them.
_SKILL_CARD_EXCLUDE: dict[str, Any] = {
    "auth_credential_encrypted": True,
    "custom_headers_encrypted": True,
    "content_integrity": dict.fromkeys(MCP_FRONTMATTER_FIELDS, True),
}

# Strong references to fire-and-forget tasks. The event loop holds only weak
# references, so an unreferenced task can be collected before it finishes.
_BACKGROUND_TASKS: set[asyncio.Task] = set()


# Dependency for normalized path
def get_normalized_path(
    skill_path: str = Path(..., description="Skill path or name"),
) -> str:
    """Normalize skill path."""
    return normalize_skill_path(skill_path)


def _require_admin_for_global_credentials(
    user_context: dict,
    auth_scheme: str | None,
) -> None:
    """Restrict the ``global_credentials`` auth scheme to administrators.

    The ``global_credentials`` scheme causes the registry to attach the
    server's shared GitHub credentials (PAT / GitHub App installation token) to
    a caller-supplied URL. Those credentials can read any private repository the
    server principal can see, so allowing a non-admin to select this scheme is a
    privilege-escalation path (a caller could exfiltrate private repo contents
    via the server's identity). Any caller-driven flow that honors the scheme
    must therefore gate it behind an actual admin check and fail closed.

    Args:
        user_context: Authenticated user context.
        auth_scheme: The auth scheme requested by the caller.

    Raises:
        HTTPException: 403 if a non-admin requests ``global_credentials``.
    """
    if auth_scheme != "global_credentials":
        return
    if not user_context.get("is_admin", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "The 'global_credentials' auth scheme uses the server's shared "
                "credentials and is restricted to administrators."
            ),
        )


def _project_skill_metadata(
    skill: SkillInfo | SkillCard,
    metadata_paths: list[str] | None,
) -> None:
    """Narrow a skill's metadata in place to the requested dot-notation paths.

    Args:
        skill: The skill whose ``metadata`` is replaced.
        metadata_paths: Normalized paths from ``parse_and_validate_metadata_fields``,
            or None to leave the metadata untouched.
    """
    if metadata_paths is None or not skill.metadata:
        return
    projected = project_metadata(skill.metadata.model_dump(), metadata_paths)
    skill.metadata = SkillMetadata(**(projected or {}))


@router.get(
    "/discovery",
    response_model=DiscoveryResponse,
    summary="Discovery endpoint for coding assistants",
)
async def discover_skills(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    query: str | None = Query(None, description="Search query"),
    tags: list[str] | None = Query(None, description="Filter by tags"),
    compatibility: str | None = Query(None, description="Filter by compatibility"),
    page: int = Query(0, ge=0),
    page_size: int = Query(100, ge=1, le=2000),
) -> DiscoveryResponse:
    """Discovery endpoint optimized for coding assistants.

    Returns lightweight metadata for efficient loading.
    """
    service = get_skill_service()
    skills = await service.list_skills_for_user(user_context)

    # Apply filters
    if tags:
        skills = [s for s in skills if any(t in s.tags for t in tags)]

    if compatibility:
        skills = [
            s
            for s in skills
            if s.compatibility and compatibility.lower() in s.compatibility.lower()
        ]

    # Pagination
    total = len(skills)
    start = page * page_size
    end = start + page_size
    paginated = skills[start:end]

    # Convert to Tier1 metadata
    tier1_skills = [
        SkillTier1_Metadata(
            path=s.path,
            name=s.name,
            description=s.description,
            skill_md_url=s.skill_md_url,
            skill_md_raw_url=s.skill_md_raw_url,
            tags=s.tags,
            compatibility=s.compatibility,
            target_agents=s.target_agents,
        )
        for s in paginated
    ]

    return DiscoveryResponse(
        skills=tier1_skills,
        total_count=total,
        page=page,
        page_size=page_size,
    )


@router.get("", summary="List all skills")
async def list_skills(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    include_disabled: bool = Query(False, description="Include disabled skills"),
    tag: str | None = Query(None, description="Filter by tag"),
    limit: int = Query(20, ge=1, le=2000, description="Number of skills to return (max 2000)"),
    offset: int = Query(0, ge=0, description="Number of skills to skip"),
    metadata_fields: list[str] | None = Query(
        None,
        description="Comma-separated metadata field paths to include (dot-notation for nested). Example: 'author,extra.team'. Omit to return full metadata.",
    ),
) -> dict:
    """List all registered skills with visibility filtering and pagination."""
    _metadata_paths = parse_and_validate_metadata_fields(metadata_fields)

    logger.debug(
        f"list_skills called: limit={limit}, offset={offset}, "
        f"tag={tag!r}, include_disabled={include_disabled}"
    )

    service = get_skill_service()

    # Determine if the caller sees every skill unfiltered. Skill visibility is a
    # SKILL-scoped concern: only an admin is exempt from per-skill visibility
    # filtering (matching list_skills_for_user, which returns all skills solely
    # for admins). Agent-scoped grants such as "all" in accessible_agents must
    # NOT unlock private/group skills -- doing so is a cross-resource permission
    # confusion. Fail closed: any non-admin (or missing user_context) takes the
    # filtered fallback path.
    is_admin = user_context.get("is_admin", False) if user_context else False
    is_unrestricted = is_admin
    # include_disabled=False (default) means "exclude disabled" which IS a filter.
    # Only include_disabled=True (show all) with no tag requires no filtering.
    has_field_filters = bool(tag or not include_disabled)

    # Dual-path pagination:
    # - Fast path: DB-level skip/limit for admins without field filters
    # - Fallback: full fetch + Python filter + slice for non-admins or field filters
    if is_unrestricted and not has_field_filters:
        # FAST PATH: DB-level pagination -- correct because no skills are filtered out
        # and no field filters need a full scan for accurate total_count
        skill_cards, db_total = await service.get_skills_paginated(
            skip=offset,
            limit=limit,
        )
        skills = [
            SkillInfo(
                id=s.id,
                path=s.path,
                name=s.name,
                description=s.description,
                skill_md_url=str(s.skill_md_url),
                skill_md_raw_url=str(s.skill_md_raw_url) if s.skill_md_raw_url else None,
                repository_url=s.repository_url,
                tags=s.tags,
                author=s.metadata.author if s.metadata else None,
                version=s.metadata.version if s.metadata else None,
                metadata=s.metadata,
                compatibility=s.compatibility,
                target_agents=s.target_agents,
                is_enabled=s.is_enabled,
                visibility=s.visibility,
                allowed_groups=s.allowed_groups,
                registry_name=s.registry_name,
                owner=s.owner,
                owner_id=s.owner_id,
                owner_provider=s.owner_provider,
                auth_scheme=s.auth_scheme,
                auth_header_name=s.auth_header_name,
                num_stars=s.num_stars,
                rating_details=s.rating_details,
                health_status=s.health_status,
                last_checked_time=s.last_checked_time,
                created_at=s.created_at,
                updated_at=s.updated_at,
                status=s.status,
                # Gateway-proxy opt-in: carry through so the card badge + edit
                # modal reflect stored state (proxy_client_url is server-derived).
                is_proxied=s.is_proxied,
                proxy_target_url=s.proxy_target_url,
                proxy_client_url=s.proxy_client_url,
            )
            for s in skill_cards
        ]
        total_count = db_total
        page_skills = skills
    else:
        # FALLBACK PATH: full fetch needed for filtering or restricted users
        all_skills = await service.list_skills_for_user(
            user_context=user_context,
            include_disabled=include_disabled,
            tag=tag,
        )
        total_count = len(all_skills)
        page_skills = all_skills[offset : offset + limit]

    has_next = (offset + limit) < total_count

    # Bulk-load security-scan summaries once and attach to the page so each card
    # colours its shield icon from the list payload instead of fetching
    # /skills/{path}/security-scan on mount (N+1 over the page).
    from ..services.skill_scanner import skill_scanner_service

    scan_summaries = await skill_scanner_service.get_scan_summaries()
    for skill in page_skills:
        # Project on every path: the fallback path returns SkillInfo objects
        # straight from the service, so projecting inside one branch skipped it.
        _project_skill_metadata(skill, _metadata_paths)
        skill.security_scan = scan_summaries.get(skill.path)
        # Redact the internal backend origin (proxy_target_url) for non-admins,
        # mirroring the MCP server read endpoints. is_proxied and the derived
        # proxy_client_url stay visible.
        redact_proxy_backend_url(skill, user_context)

    logger.info(
        f"Returning {len(page_skills)} skills for user "
        f"{user_context.get('username', 'unknown')} "
        f"(total: {total_count}, offset: {offset}, limit: {limit})"
    )
    return {
        "skills": [skill.model_dump(mode="json") for skill in page_skills],
        "total_count": total_count,
        "limit": limit,
        "offset": offset,
        "has_next": has_next,
    }


@router.post("/parse-skill-md", summary="Parse SKILL.md content from URL")
async def parse_skill_md(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    url: str = Query(
        ...,
        max_length=4096,
        description="URL to SKILL.md file",
    ),
    auth_scheme: str = Query(
        "none", description="Auth scheme: none, global_credentials, bearer, api_key"
    ),
    auth_header_name: str | None = Query(None, description="Custom header name for api_key scheme"),
    auth_credential: str | None = Header(
        None,
        alias="X-Auth-Credential",
        description="Plaintext credential for bearer/api_key (sent as a request header, "
        "never a query parameter, so it is not captured in access/audit logs)",
    ),
) -> dict:
    """Parse SKILL.md content and extract metadata.

    Returns name, description, version, and tags from the SKILL.md file.
    Useful for auto-populating the skill registration form.
    Accepts optional auth parameters for parsing private repo SKILL.md files.

    The credential for bearer/api_key schemes is accepted via the
    ``X-Auth-Credential`` request header (not a query parameter) so it never
    lands in web-server access logs, proxy logs, browser history, or the audit
    log's captured query parameters.
    """
    # Authorization: this registration helper drives a server-side fetch of a
    # caller-supplied URL (SSRF is mitigated by the service's _is_safe_url
    # allowlist, but the fetch should still be limited to users who may
    # register skills), so require the publish_skill permission like
    # check_skill_duplicates / register_skill.
    publish_permissions = (user_context.get("ui_permissions") or {}).get("publish_skill", [])
    if not publish_permissions:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to register skills",
        )

    # The global_credentials scheme uses the server's shared GitHub token;
    # only admins may select it (fail closed for everyone else).
    _require_admin_for_global_credentials(user_context, auth_scheme)

    service = get_skill_service()
    try:
        result = await service.parse_skill_md(
            url,
            auth_scheme=auth_scheme,
            auth_credential=auth_credential,
            auth_header_name=auth_header_name,
        )
        return {
            "success": True,
            "name": result.get("name"),
            "name_slug": result.get("name_slug"),
            "description": result.get("description"),
            "version": result.get("version"),
            "tags": result.get("tags", []),
            "content_version": result.get("content_version"),
            "skill_md_url": result.get("skill_md_url"),
            "skill_md_raw_url": result.get("skill_md_raw_url"),
            "repository_url": result.get("repository_url"),
        }
    except SkillUrlValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to parse SKILL.md: {e.reason}"
        )


@router.get("/search", summary="Search skills")
async def search_skills(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    q: str = Query(
        ...,
        description="Lexical substring search across skill name, description, tags, and metadata",
    ),
    tags: str | None = Query(None, description="Comma-separated tags to filter by"),
    include_deprecated: bool = Query(False, description="Include deprecated skills in results"),
    include_draft: bool = Query(False, description="Include draft skills in results"),
) -> dict:
    """Search for skills by name, description, tags, and metadata.

    Uses lexical (substring) search with basic relevance scoring, not
    hybrid/semantic. For vector-based search, use POST /api/search/semantic instead.
    Deprecated and draft skills are excluded by default.
    """
    service = get_skill_service()
    skills = await service.list_skills_for_user(user_context)

    query_lower = q.lower()
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    # Build set of excluded lifecycle statuses
    excluded_statuses: set[str] = set()
    if not include_deprecated:
        excluded_statuses.add("deprecated")
    if not include_draft:
        excluded_statuses.add("draft")

    matching_skills: list[dict[str, Any]] = []
    for skill in skills:
        # Filter by lifecycle status
        skill_status = getattr(skill, "status", "active") or "active"
        if skill_status in excluded_statuses:
            continue

        score = 0.0

        # Match in name (highest priority)
        if query_lower in skill.name.lower():
            score += 0.5

        # Match in description
        if skill.description and query_lower in skill.description.lower():
            score += 0.3

        # Match in tags
        skill_tags_lower = [t.lower() for t in (skill.tags or [])]
        if any(query_lower in t for t in skill_tags_lower):
            score += 0.2

        # Match in metadata (author, version, extra key-value pairs)
        skill_meta_dict: dict[str, Any] = {}
        if skill.metadata:
            if skill.metadata.author:
                skill_meta_dict["author"] = skill.metadata.author
            if skill.metadata.version:
                skill_meta_dict["version"] = skill.metadata.version
            if skill.metadata.extra:
                skill_meta_dict.update(skill.metadata.extra)
        metadata_text = flatten_metadata_to_text(skill_meta_dict)
        if metadata_text and query_lower in metadata_text.lower():
            score += 0.1

        # Filter by specified tags
        if tag_list:
            if not all(t.lower() in skill_tags_lower for t in tag_list):
                continue

        if score > 0:
            matching_skills.append(
                {
                    "path": skill.path,
                    "name": skill.name,
                    "description": skill.description,
                    "tags": skill.tags,
                    "visibility": skill.visibility,
                    "is_enabled": skill.is_enabled,
                    "status": skill_status,
                    "relevance_score": score,
                }
            )

    # Sort by relevance score descending
    matching_skills.sort(key=lambda x: x["relevance_score"], reverse=True)

    return {
        "query": q,
        "skills": matching_skills,
        "total_count": len(matching_skills),
    }


@router.get(
    "/mcp-manifests",
    response_model=SkillMcpManifestList,
    summary="List the caller's skills for the MCP Skills extension",
)
async def list_mcp_manifests(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
) -> SkillMcpManifestList:
    """Return the caller's skills in the shape the MCP Skills extension (SEP-2640) needs.

    The AI Registry tools server calls this with each caller's own token to
    answer ``skills/list``, ``skills/get`` and ``resources/read`` on
    ``skill://`` URIs. A skill is included when the caller could read it
    through ``GET /api/skills/{path}/content`` (read-only ``view_all`` does
    not widen this list), it is enabled, it is not tagged
    ``security-pending``, and its integrity baseline gives a SHA-256 and a
    size for every file. Every other readable skill counts in
    ``skipped_count``; ``GET /api/skills/{path}/mcp-status`` says why.

    Declared before every ``/{skill_path:path}`` route so ``mcp-manifests``
    is never read as a skill path (the name is also reserved).
    """
    service = get_skill_service()
    try:
        return await service.list_mcp_manifests_for_user(user_context)
    except RuntimeError as e:
        logger.error(f"MCP manifests failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not read skill integrity records; try again",
        ) from e


@router.get(
    "/{skill_path:path}/mcp-status",
    response_model=SkillMcpStatus,
    summary="Say whether a skill is served over the MCP Skills extension",
)
async def get_mcp_status(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
) -> SkillMcpStatus:
    """Return whether ``skills/list`` includes this skill for readers, and why not.

    Returns 404 both when the skill does not exist and when the caller cannot
    read it, so this route cannot be used to find private skills. The reason
    includes details (file paths, the ambiguous value, the frontmatter name)
    only for callers who may read the skill's content; a read-only
    ``view_all`` caller who may not gets the reason without them.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)
    if not skill or not _user_can_read_skill(skill, user_context):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )
    include_detail = _user_can_access_skill(skill, user_context)
    return await service.get_mcp_status(normalized_path, include_detail=include_detail)


@router.get("/{skill_path:path}/integrity", summary="Get content integrity status")
async def get_integrity_status(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
) -> dict:
    """Return the stored content integrity record for a skill.

    This is a read-only view of the baseline hashes and drift state
    that were computed at registration and updated on every content fetch.
    No external requests are made.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)

    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )

    _require_readable_skill(skill, user_context, normalized_path)

    integrity = skill.content_integrity
    if not integrity:
        return {
            "path": normalized_path,
            "has_baseline": False,
            "message": "No integrity baseline. Re-register the skill to compute one.",
        }

    return {
        "path": normalized_path,
        "has_baseline": True,
        "composite_hash": integrity.composite_hash,
        "computed_at": integrity.computed_at.isoformat() if integrity.computed_at else None,
        "drift_detected": integrity.drift_detected,
        "last_drift_check": integrity.last_drift_check.isoformat()
        if integrity.last_drift_check
        else None,
        "drifted_files": integrity.drifted_files,
        "file_count": len(integrity.file_hashes),
        "files": [
            {"path": fh.path, "sha256": fh.sha256, "size_bytes": fh.size_bytes}
            for fh in integrity.file_hashes
        ],
    }


@router.get("/{skill_path:path}/health", summary="Check skill health")
async def check_skill_health(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
) -> dict:
    """Check skill health by performing HEAD request to SKILL.md URL.

    Retries with a GET when the server answers HEAD with 405 or 501. Returns
    health status, HTTP status code, and response time. Stores the result as
    the skill's ``health_status`` only when it is conclusive: reachable, gone
    (404 or 410), or blocked by the SSRF guard. A rate limit, server error or
    timeout is reported but leaves the stored status unchanged.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()

    # Authorization: a health probe both confirms existence and triggers an
    # outbound request to the skill's URL, so gate it behind view access like
    # the sibling read endpoints. Otherwise a private/group skill could be
    # probed by any authenticated user.
    skill = await service.get_skill(normalized_path)
    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )
    _require_readable_skill(skill, user_context, normalized_path)
    if not _user_can_access_skill(skill, user_context):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="You do not have access to this skill"
        )

    result = await service.check_skill_health(normalized_path)
    return {
        "path": normalized_path,
        "healthy": result["healthy"],
        "status_code": result["status_code"],
        "error": result["error"],
        "response_time_ms": result["response_time_ms"],
    }


MAX_RESOURCE_SIZE = 512 * 1024  # 512 KB


def _decode_text_asset(
    content: bytes,
) -> str | None:
    """Decode an asset as text, or return None when it should be treated as binary.

    Uses the strict UTF-8 decoder, so a returned string always encodes back to
    exactly ``content``. A NUL byte also marks the asset as binary: it never
    appears in a text template, but does appear in UTF-16 text and in many
    small binary formats that happen to be valid UTF-8.

    Args:
        content: Raw bytes fetched for an ``asset`` resource.

    Returns:
        The decoded text, or None when the bytes are not NUL-free UTF-8.
    """
    if b"\x00" in content:
        return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _base64_content_response(
    path: str,
    content: bytes,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a file's exact bytes as base64, for ``encoding=base64`` reads.

    The MCP Skills extension serves these bytes to clients that check them
    against a SHA-256, so they must not pass through any text decoding.
    """
    return {
        "content_base64": base64.b64encode(content).decode("ascii"),
        "encoding": "base64",
        "size_bytes": len(content),
        "path": path,
        **(extra or {}),
    }


async def _skill_md_display_fields(
    content: str,
    include_frontmatter: bool,
) -> dict[str, Any]:
    """Return the viewer's frontmatter fields for a SKILL.md read that asks for them.

    The viewer renders these instead of parsing YAML in the browser, so the
    viewer and registration read frontmatter the same way. Other callers do
    not ask and pay nothing. A first parse of a large frontmatter can take
    tens of milliseconds, so it runs off the event loop; repeats are cached.

    Args:
        content: The SKILL.md document.
        include_frontmatter: The request's ``include_frontmatter`` flag.

    Returns:
        ``frontmatter`` and ``frontmatter_block`` (see
        ``parse_skill_md_for_display``), or an empty dict when not requested
        or when the document is too large for the viewer.
    """
    if not include_frontmatter:
        return {}
    return await asyncio.to_thread(parse_skill_md_for_display, content)


def _is_owner_or_admin(
    skill: SkillCard,
    user_context: dict,
) -> bool:
    """True when the caller is an admin or the skill's owner."""
    return is_owner_or_admin(skill, user_context, entity_type="skill", action="read")


def _refuse_held_content(
    skill: SkillCard,
    user_context: dict,
) -> None:
    """Raise unless the skill's content may be served to this caller (issue #2200).

    Content waiting for its security scan, or that failed it, is served to
    nobody. A disabled skill is served only to its owner or an admin, so an
    owner can still preview a skill they turned off.
    """
    integrity = skill.content_integrity
    if integrity is not None and integrity.scan_status == SCAN_STATUS_PENDING:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This skill's content is waiting for its security scan; try again shortly.",
        )
    if integrity is not None and integrity.scan_status == SCAN_STATUS_FAILED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This skill's content did not pass its security scan. Fix it at the source, "
                "then update the skill with accept_new_content: true."
            ),
        )
    if not skill.is_enabled and not _is_owner_or_admin(skill, user_context):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This skill is disabled.")


async def _serve_only_baseline_bytes(
    service: SkillService,
    skill: SkillCard,
    file_path: str,
    content: bytes,
) -> None:
    """Raise 409 unless the fetched bytes match the skill's approved baseline."""
    try:
        await verify_served_bytes(service, skill, file_path, content)
    except SkillContentDriftError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    if skill.content_integrity is not None:
        _run_in_background(_record_drift_check_time(service, skill.path))


async def _record_drift_check_time(
    service: SkillService,
    skill_path: str,
) -> None:
    """Record when the skill's served bytes were last checked against its baseline."""
    await service.update_skill(
        skill_path, {"content_integrity.last_drift_check": datetime.now(UTC).isoformat()}
    )


@router.get("/{skill_path:path}/content", summary="Get SKILL.md content")
async def get_skill_content(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    resource: str | None = Query(
        None,
        description="Optional relative path to a companion resource file. "
        "When omitted, returns SKILL.md content.",
    ),
    include_frontmatter: bool = Query(
        False,
        description="For a SKILL.md read, also return the parsed frontmatter "
        "(frontmatter, frontmatter_block) for display. Ignored with resource.",
    ),
    encoding: Literal["text", "base64"] = Query(
        "text",
        description="'base64' returns the exact fetched bytes of SKILL.md or the "
        "resource in content_base64, with no text decoding. Used by the MCP Skills "
        "extension, which checks the bytes against a SHA-256.",
    ),
) -> dict:
    """Fetch skill content.

    With ``encoding=base64`` every read (SKILL.md or a resource) returns
    ``content_base64``, ``encoding``, ``size_bytes`` and ``path`` holding the
    exact bytes, after the same access, drift, manifest and size checks.

    Without ``resource``: returns SKILL.md markdown and the resource manifest.
    With ``include_frontmatter=true`` the SKILL.md response also carries two
    fields for display. ``frontmatter`` is the leading ``---`` block parsed
    with the loader registration uses: a mapping of strings, lists and nested
    mappings, or ``null`` when the document has no block or the block is not
    valid, plain YAML. ``frontmatter_block`` is that block exactly as
    ``content`` starts with it, marker lines included, or ``null`` when there
    is no block; the markdown body is the rest of ``content``. Both fields are
    omitted for a document longer than 524,288 characters. ``content`` is
    always the whole, unchanged document.

    With ``resource``: returns the content of the specified companion file
    (validated against the stored manifest to prevent path traversal).
    ``reference``, ``script`` and ``agent`` resources are returned as text in
    ``content`` (invalid bytes are replaced, not rejected). ``asset`` resources
    that are valid UTF-8 with no NUL bytes (templates, schemas, data files) are
    also returned as text in ``content``, byte-exact. Other assets are returned
    as base64 in ``content_base64`` with ``encoding: "base64"``. The asset shape
    depends on the file's bytes, so clients must branch on ``encoding`` rather
    than on the path. Every resource response includes ``size_bytes``, the byte
    length of the file as fetched upstream. Every branch returns JSON, so an
    attacker-controlled extension or body can never select an executable
    response content type.

    A SKILL.md read also updates the skill's ``health_status``: a successful
    read, or serving inline content, marks a skill that is not already healthy
    as healthy, and a 404 or 410 from the SKILL.md URL marks a skill that is
    not already unhealthy as unhealthy. Other failures, and companion resource
    reads, leave it unchanged.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)

    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )

    # Not a view_all read (issue #2099): fetching content uses the skill's stored
    # credential and records health and drift state (which can toggle the skill),
    # so holders of view_all alone keep today's rule here.
    _require_readable_skill(skill, user_context, normalized_path)
    if not _user_can_access_skill(skill, user_context):
        detail = VIEW_ALL_SKILL_CONTENT_DENIED if can_view_all(user_context) else "Access denied"
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)

    if skill.content_integrity and skill.content_integrity.drift_detected:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Content drift detected for {normalized_path}. "
                f"Drifted files: {', '.join(skill.content_integrity.drifted_files)}. "
                "The skill has been disabled. Update it with accept_new_content: true "
                "to accept the new content."
            ),
        )

    _refuse_held_content(skill, user_context)

    # For federated skills with inline content, serve directly from DB. Serving
    # it is a successful SKILL.md read, so record that as health too.
    if skill.skill_md_content:
        if resource is not None:
            # Inline skills store SKILL.md only; there is no companion file to serve.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Resource '{resource}' not found: this skill has no companion files",
            )
        if skill.health_status != "healthy":
            _run_in_background(service.record_skill_health(normalized_path, healthy=True))
        if encoding == "base64":
            return _base64_content_response(
                "SKILL.md", skill.skill_md_content.encode("utf-8"), {"source": "inline"}
            )
        return {
            "content": skill.skill_md_content,
            "source": "inline",
            "path": normalized_path,
            **(await _skill_md_display_fields(skill.skill_md_content, include_frontmatter)),
        }

    raw_url = skill.skill_md_raw_url or skill.skill_md_url
    if not raw_url:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No SKILL.md URL configured for this skill",
        )

    try:
        if resource is not None:
            manifest = skill.resource_manifest
            if not manifest:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="No resource manifest available for this skill",
                )
            all_resources = (
                manifest.references + manifest.scripts + manifest.agents + manifest.assets
            )
            matched = [r for r in all_resources if r.path == resource]
            if not matched:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Resource '{resource}' not found in manifest",
                )

            from ..utils.url_utils import derive_resource_url

            resource_url = derive_resource_url(str(raw_url), resource)
            response = await _fetch_authenticated_content(
                resource_url,
                skill,
                max_size=MAX_RESOURCE_SIZE,
            )

            await _serve_only_baseline_bytes(service, skill, resource, response.content)
            if encoding == "base64":
                return _base64_content_response(
                    resource, response.content, {"type": matched[0].type}
                )

            # Every branch returns JSON. Returning a raw Response would let the
            # registrant's file extension choose the content type (for example
            # text/html or image/svg+xml), which turns a public skill asset
            # into stored XSS on this origin. Text assets (templates, schemas)
            # come back in ``content`` byte-exact; binary assets come back as
            # base64. Which shape an asset gets depends on its bytes, so it can
            # change for one path if the upstream file is re-encoded.
            if matched[0].type == "asset":
                text = _decode_text_asset(response.content)
                # The shape can change for one path when the upstream file is
                # re-encoded, so record which one this fetch produced.
                logger.debug(
                    "Asset %s for skill %s returned as %s (%d bytes)",
                    resource,
                    normalized_path,
                    "base64" if text is None else "text",
                    len(response.content),
                )
                if text is None:
                    return {
                        "content_base64": base64.b64encode(response.content).decode("ascii"),
                        "encoding": "base64",
                        "size_bytes": len(response.content),
                        "path": resource,
                        "type": matched[0].type,
                        "url": resource_url,
                    }
            else:
                # Decode the raw bytes as UTF-8 rather than use response.text,
                # which honors an upstream-declared charset. Assets are judged
                # on their raw bytes above, and every resource type must use
                # the same decode policy for downloads to stay byte-exact.
                text = response.content.decode("utf-8", errors="replace")

            return {
                "content": text,
                "size_bytes": len(response.content),
                "path": resource,
                "type": matched[0].type,
                "url": resource_url,
            }

        response = await _fetch_authenticated_content(str(raw_url), skill)

        await _serve_only_baseline_bytes(service, skill, "SKILL.md", response.content)
        # A successful fetch only writes when it changes the recorded state, so
        # the hot read path does not write on every call.
        if skill.health_status != "healthy":
            _run_in_background(service.record_skill_health(normalized_path, healthy=True))
        if encoding == "base64":
            return _base64_content_response("SKILL.md", response.content)

        text = response.text
        result: dict[str, Any] = {
            "content": text,
            "url": str(raw_url),
            **(await _skill_md_display_fields(text, include_frontmatter)),
        }
        if skill.resource_manifest:
            result["resource_manifest"] = skill.resource_manifest.model_dump()
        if skill.content_integrity:
            result["drift_detected"] = skill.content_integrity.drift_detected
        return result

    except SkillContentSSRFError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"URL failed SSRF validation: {e.url}",
        )
    except SkillContentTooLargeError as e:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(e),
        )
    except SkillContentFetchError as e:
        # Record only a SKILL.md that is gone. Rate limits, 5xx and timeouts are
        # transient, and a caller can provoke them by hammering this route, so
        # they must not flip health. A missing companion resource says nothing
        # about SKILL.md itself. Like the success path, write only on a change.
        if (
            resource is None
            and e.upstream_status in SKILL_MD_GONE_STATUSES
            and skill.health_status != "unhealthy"
        ):
            await _record_skill_md_gone(service, normalized_path)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(e),
        )


@router.get(
    "/{skill_path:path}/tools",
    response_model=ToolValidationResult,
    summary="Get required tools with availability",
)
async def get_skill_tools(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
) -> ToolValidationResult:
    """Get required tools for a skill with availability status."""
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)

    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    _require_readable_skill(skill, user_context, normalized_path)

    tool_service = get_tool_validation_service()
    return await tool_service.validate_tools_available(skill, user_context=user_context)


@router.get("/{skill_path:path}/rating", response_model=dict, summary="Get skill rating")
async def get_skill_rating(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
) -> dict:
    """Get rating information for a skill.

    Returns the average rating and list of individual ratings.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()

    # Check skill exists and user has access
    skill = await service.get_skill(normalized_path)
    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    _require_readable_skill(skill, user_context, normalized_path)

    return {
        "num_stars": skill.num_stars,
        "rating_details": skill.rating_details,
    }


# ---------------------------------------------------------------------------
# Security scan endpoints (must be before catch-all GET /{skill_path:path})
# ---------------------------------------------------------------------------


@router.get(
    "/{skill_path:path}/security-scan",
    response_model=dict,
    summary="Get skill security scan results",
)
async def get_skill_security_scan(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path"),
) -> dict:
    """Get the latest security scan results for a skill."""
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()

    skill = await service.get_skill(normalized_path)
    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )

    _require_readable_skill(skill, user_context, normalized_path)

    from ..services.skill_scanner import skill_scanner_service

    scan_result = await skill_scanner_service.get_scan_result(normalized_path)
    if not scan_result:
        return {"message": "No security scan results available", "skill_path": normalized_path}

    return redact_scan_result_for_non_admin(scan_result, user_context)


def _changed_file(
    skill: SkillCard,
    files: dict[str, bytes],
    composite_hash: str,
) -> str | None:
    """Name a file whose fetched bytes differ from the stored baseline, or None.

    Compares file by file, so a single changed file is caught even when the
    stored composite hash still matches, then falls back to the composite.
    """
    import hashlib

    baseline = {fh.path: fh.sha256 for fh in skill.content_integrity.file_hashes}
    for rel_path, content in files.items():
        if baseline.get(rel_path) != hashlib.sha256(content).hexdigest():
            return rel_path
    for rel_path in baseline:
        if rel_path not in files:
            return rel_path
    if composite_hash != skill.content_integrity.composite_hash:
        return "SKILL.md"
    return None


async def _fetch_current_baseline(
    skill: SkillCard,
    service: SkillService,
) -> tuple[dict[str, bytes], str]:
    """Fetch the skill's files and confirm they still match its baseline.

    Raises:
        HTTPException: 400 when the files cannot be fetched or exceed the
            limits; 409 (after recording drift) when they changed.
    """
    try:
        fetched = await service.fetch_baseline_files(skill)
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    if fetched is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not fetch the skill's SKILL.md",
        )
    files, composite_hash = fetched
    changed = _changed_file(skill, files, composite_hash)
    if changed is not None:
        await service.record_drift(skill.path, skill.content_integrity.composite_hash, changed)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"{changed} changed since the skill's content was approved; the skill has "
                "been disabled. Update it with accept_new_content: true to accept the new "
                "content."
            ),
        )
    return files, composite_hash


async def _rescan_current_baseline(
    skill: SkillCard,
    service: SkillService,
):
    """Scan the skill's approved bytes, checked against its baseline first."""
    files, composite_hash = await _fetch_current_baseline(skill, service)
    await service.hold_baseline_for_scan(skill.path, composite_hash)
    result = await scan_fetched_content(skill, files, composite_hash, service, False)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The skill's files could not be prepared for scanning",
        )
    return result


async def _scan_after_baseline_sync(
    skill: SkillCard,
    service: SkillService,
) -> None:
    """Background scan after refresh-resources fingerprinted new files."""
    try:
        files, composite_hash = await _fetch_current_baseline(skill, service)
    except HTTPException as e:
        logger.warning("Scan after resource refresh of %s not run: %s", skill.path, e.detail)
        return
    await scan_fetched_content(skill, files, composite_hash, service, False)


@router.post(
    "/{skill_path:path}/release-reviewed",
    response_model=dict,
    summary="Release content that failed its security scan, after review (admin only)",
)
async def release_reviewed_skill(
    http_request: Request,
    request: SkillReleaseReviewedRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Serve a skill whose current content failed its security scan, on an admin's review.

    For a finding the admin has judged a false positive. The release covers
    only the content the scan checked: accepting new content, a URL change or
    a rescan replaces it. The admin, the time and the reason are stored on the
    baseline and in the audit log. Returns 409 when the content has not failed
    a scan.
    """
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    if not await service.get_skill(normalized_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )

    reviewer = str(user_context.get("username") or "unknown")
    set_audit_action(
        http_request,
        "release_reviewed",
        "skill",
        resource_id=normalized_path,
        description=f"Released after a failed scan: {request.reason[:200]}",
    )
    try:
        released = await service.release_after_review(normalized_path, reviewer, request.reason)
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    if not released:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The skill's content changed while it was being released; review it again",
        )
    return {"path": normalized_path, "scan_status": "reviewed", "is_enabled": True}


@router.post(
    "/{skill_path:path}/rescan",
    response_model=dict,
    summary="Trigger manual security scan",
)
async def rescan_skill(
    http_request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Trigger a manual security scan for a skill. Admin only."""
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()

    skill = await service.get_skill(normalized_path)
    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Skill not found: {normalized_path}",
        )

    set_audit_action(
        http_request,
        "rescan",
        "skill",
        resource_id=normalized_path,
        description=f"Manual security scan for skill {normalized_path}",
    )

    if skill.content_integrity is not None and not skill.skill_md_content:
        result = await _rescan_current_baseline(skill, service)
        return result.model_dump()

    from ..services.skill_scanner import skill_scanner_service

    try:
        fetch_url, fetch_headers = await _build_skill_fetch_request(
            str(skill.skill_md_raw_url or skill.skill_md_url),
            skill,
        )
        # Read before scanning: the new result replaces it as the latest.
        previous_scan = await skill_scanner_service.get_scan_result(normalized_path)
        result = await skill_scanner_service.scan_skill(
            skill_path=normalized_path,
            skill_md_url=fetch_url,
            headers=fetch_headers or None,
        )
        if result.is_safe:
            new_tags = tags_after_passing_scan(skill.tags, previous_scan)
            if new_tags is not None:
                await service.update_skill(normalized_path, {"tags": new_tags})
                logger.info(
                    f"Removed 'security-pending' from skill {normalized_path} "
                    f"after a passing rescan"
                )
        return result.model_dump()

    except Exception as e:
        logger.error(f"Manual security scan failed for skill '{normalized_path}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Security scan failed: {str(e)}",
        )


@router.post(
    "/{skill_path:path}/refresh-resources",
    response_model=dict,
    summary="Refresh skill resource manifest",
)
async def refresh_skill_resources(
    http_request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Re-discover companion resource files and update the stored manifest.

    Useful when new files have been added to the skill's repository directory
    without re-registering the skill.
    """
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)

    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    if not _user_can_modify_skill(skill, user_context):
        # A caller who cannot read the skill gets the same 404 as for a missing one.
        _require_readable_skill(skill, user_context, normalized_path)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    set_audit_action(
        http_request,
        "refresh_resources",
        "skill",
        resource_id=normalized_path,
        description=f"Refresh resource manifest for {normalized_path}",
    )

    raw_url = str(skill.skill_md_raw_url or skill.skill_md_url)
    auth_scheme, credential, auth_header_name = _decrypt_skill_auth(skill)

    try:
        manifest = await _discover_skill_resources(
            raw_url,
            auth_scheme=auth_scheme,
            auth_credential=credential,
            auth_header_name=auth_header_name,
        )
    except SkillValidationError as e:
        # The stored manifest and baseline stay as they were.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    updates = {"resource_manifest": manifest.model_dump() if manifest else None}
    updated = await service.update_skill(normalized_path, updates)

    # Keep the integrity baseline in step with the new manifest, so the skill
    # stays verifiable for the MCP Skills extension.
    hashed_files: list[str] = []
    unhashed_files: list[str] = []
    if updated is not None:
        hashed_files, unhashed_files = await service.sync_baseline_with_manifest(updated)
    if hashed_files:
        # New files are withheld until a scan of them passes (issue #2200).
        synced = await service.get_skill(normalized_path)
        if synced is not None and synced.content_integrity is not None:
            if synced.content_integrity.scan_status == SCAN_STATUS_PENDING:
                _run_in_background(_scan_after_baseline_sync(synced, service))

    total = 0
    if manifest:
        total = (
            len(manifest.references)
            + len(manifest.scripts)
            + len(manifest.agents)
            + len(manifest.assets)
        )

    return {
        "path": normalized_path,
        "resources_discovered": total,
        "resource_manifest": manifest.model_dump() if manifest else None,
        "hashed_files": hashed_files,
        "unhashed_files": unhashed_files,
    }


@router.get(
    "/{skill_path:path}",
    response_model=SkillCard,
    response_model_exclude=_SKILL_CARD_EXCLUDE,
    summary="Get a skill by path",
)
async def get_skill(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    metadata_fields: list[str] | None = Query(
        None,
        description=(
            "Comma-separated metadata field paths to include (dot-notation for nested). "
            "Example: 'author,extra.team'. Omit to return full metadata."
        ),
    ),
) -> SkillCard:
    """Get a specific skill by its path."""
    normalized_path = normalize_skill_path(skill_path)
    service = get_skill_service()
    skill = await service.get_skill(normalized_path)

    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    # Check visibility
    _require_readable_skill(skill, user_context, normalized_path)

    # Apply metadata projection if requested (Issue #1277)
    _metadata_paths = parse_and_validate_metadata_fields(metadata_fields)
    _project_skill_metadata(skill, _metadata_paths)

    # Redact the internal backend origin for non-admins (mirrors the list path).
    redact_proxy_backend_url(skill, user_context)
    return skill


@router.post(
    "/check-duplicates",
    response_model=DuplicateCheckResult,
    summary="Check whether a skill registration would duplicate an existing one",
)
async def check_skill_duplicates(
    payload: SkillDuplicateCheckRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
) -> DuplicateCheckResult:
    """Advisory duplicate check for skill registrations.

    Always returns 200; the response shape signals matches via
    ``collision_with`` (exact-URL hit on ``skill_md_url``) and
    ``advisory_matches`` (similarity hits). The endpoint does not
    block registration — callers are free to proceed even when matches
    are returned.
    """
    ui_permissions = user_context.get("ui_permissions", {})
    publish_permissions = ui_permissions.get("publish_skill", [])
    if not publish_permissions:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to register skills",
        )

    if not payload.name.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="name must not be blank",
        )

    service = get_duplicate_check_service()
    return await service.check(
        name=payload.name,
        description=payload.description,
        identity_url=payload.skill_md_url,
        self_path=payload.self_path,
        user_context=user_context,
    )


@router.post(
    "",
    response_model=SkillCard,
    response_model_exclude=_SKILL_CARD_EXCLUDE,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new skill",
)
async def register_skill(
    http_request: Request,
    request: SkillRegistrationRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> SkillCard:
    """Register a new skill in the registry."""
    # Authorization: require the publish_skill UI permission, mirroring
    # check_skill_duplicates and register_agent. Without this any authenticated
    # user could register a skill (and drive an outbound fetch/scan of an
    # attacker-supplied URL). nginx_proxied_auth only authenticates.
    publish_permissions = (user_context.get("ui_permissions") or {}).get("publish_skill", [])
    if not publish_permissions:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to register skills",
        )

    # The global_credentials scheme uses the server's shared GitHub token;
    # only admins may persist a skill that relies on it (fail closed).
    _require_admin_for_global_credentials(user_context, getattr(request, "auth_scheme", None))

    # Set audit action for skill registration
    # Note: path is derived from name, so use name as resource_id
    set_audit_action(
        http_request,
        "create",
        "skill",
        resource_id=request.name,
        description=f"Register skill {request.name}",
    )

    # Registration gate check (admission control, issue #809)
    gate_result = await check_registration_gate(
        asset_type="skill",
        operation="register",
        source_api="/api/skills",
        registration_payload=request.model_dump(mode="json"),
        raw_headers=http_request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied skill '{request.name}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    # Enforced-status policy (Issue #1330). Use model_fields_set to tell an
    # omitted status (force to enforced) from an explicit one (reject on
    # mismatch). When the policy is unset, the request value is unchanged.
    requested_status = request.status if "status" in request.model_fields_set else None
    try:
        effective_status = enforce_registration_status(requested_status, "skill")
    except EnforcedStatusError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    if effective_status:
        request.status = effective_status

    # Feature-flag gate (#1276): reject a caller-supplied id when the flag is off
    # (fail-closed). Charset/length are already validated by the request model.
    from ..services._asset_id import (
        InvalidAssetIdError,
        check_caller_supplied_id_allowed,
    )

    try:
        check_caller_supplied_id_allowed(request.id, settings.allow_caller_supplied_asset_id)
    except InvalidAssetIdError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid asset id: {e}",
        )

    service = get_skill_service()
    owner = user_context.get("username")

    try:
        fetched_files: dict[str, bytes] = {}
        skill = await service.register_skill(
            request=request,
            owner=owner,
            validate_url=True,
            fetched_files=fetched_files,
            **owner_fields_for_create(user_context, entity_type="skill", path=request.name),
        )
        logger.info(f"Registered skill: {skill.name} by {owner}")
        if request.id is not None:
            ASSET_ID_SUPPLIED_TOTAL.labels(asset_type="skill").inc()

        # Security scan in the background. With a fetched baseline, the scanner
        # checks exactly the fingerprinted bytes and the content is withheld until
        # the result is recorded (issue #2200). Without one (the fetch failed),
        # fall back to scanning the source URL.
        integrity = skill.content_integrity
        if fetched_files and integrity is not None:
            if integrity.scan_status == SCAN_STATUS_PENDING:
                _run_in_background(
                    scan_fetched_content(
                        skill, fetched_files, integrity.composite_hash, service, False
                    )
                )
        else:
            _run_in_background(_perform_skill_security_scan_on_registration(skill, service))
        _run_in_background(
            send_registration_webhook(
                event_type="registration",
                registration_type="skill",
                card_data=strip_mcp_frontmatter(skill.model_dump(mode="json")),
                performed_by=owner,
            )
        )

        return skill

    except SkillUrlValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid SKILL.md URL: {e.reason}"
        )
    except SkillAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except AssetIdConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Skill with id '{e.asset_id}' already exists",
        )
    except SkillServiceError as e:
        logger.error(f"Failed to register skill: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to register skill"
        )


def _keep_server_managed_tags(
    existing: SkillCard,
    updates: dict[str, Any],
) -> None:
    """Keep the tags only the registry may set when a PUT sends its own tags.

    ``security-pending`` is cleared only by a passing scan and
    ``content-drifted`` only by accepting new content, so a request cannot
    drop either one by leaving it out of ``tags``.
    """
    if "tags" not in updates:
        return
    tags = list(updates.get("tags") or [])
    for managed in (SECURITY_PENDING_TAG, CONTENT_DRIFTED_TAG):
        if managed in (existing.tags or []) and managed not in tags:
            tags.append(managed)
    updates["tags"] = tags


def _clear_credential_on_host_change(
    existing: SkillCard,
    updates: dict[str, Any],
) -> None:
    """Drop the stored credential when the SKILL.md host changes and none is sent.

    A credential was given for one host; it must not follow the skill to
    another. The owner sends the credential again with the new URL.
    """
    if "skill_md_url" not in updates or "auth_credential_encrypted" in updates:
        return
    if not existing.auth_credential_encrypted:
        return
    old_host = urlsplit(str(existing.skill_md_raw_url or existing.skill_md_url)).hostname
    new_host = urlsplit(translate_skill_url(str(updates["skill_md_url"]))[1]).hostname
    if (old_host or "").lower() == (new_host or "").lower():
        return
    updates["auth_credential_encrypted"] = None
    updates["auth_header_name"] = None
    updates["credential_updated_at"] = None
    logger.info("Cleared the stored credential of %s: its SKILL.md host changed", existing.path)


def _was_disabled_by_drift(
    skill: SkillCard,
) -> bool:
    """True when the skill is disabled and its baseline records drift."""
    integrity = skill.content_integrity
    return (not skill.is_enabled) and integrity is not None and integrity.drift_detected


async def _after_content_refresh(
    existing: SkillCard,
    updated: SkillCard,
    fetched_files: dict[str, bytes],
    user_context: dict,
    service: SkillService,
) -> None:
    """Scan freshly fetched content, or release it when scanning is off.

    A skill that drift had disabled is enabled again only once its new
    content is released, and only when the caller may toggle the skill.
    """
    reenable = _was_disabled_by_drift(existing) and _user_can_modify_skill(
        existing, user_context, action="toggle"
    )
    integrity = updated.content_integrity
    if integrity is None:
        return
    if integrity.scan_status == SCAN_STATUS_PENDING:
        logger.info(
            "Content of %s refreshed; scan started, re-enable after a pass: %s",
            updated.path,
            reenable,
        )
        _run_in_background(
            scan_fetched_content(
                updated, fetched_files, integrity.composite_hash, service, reenable
            )
        )
        return
    if reenable:
        await service.toggle_skill(updated.path, enabled=True)
        logger.info("Re-enabled %s: new content accepted and scanning is off", updated.path)


@router.put(
    "/{skill_path:path}",
    response_model=SkillCard,
    response_model_exclude=_SKILL_CARD_EXCLUDE,
    summary="Update a skill",
)
async def update_skill(
    http_request: Request,
    request: SkillRegistrationRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> SkillCard:
    """Update an existing skill.

    The name cannot change: a request with a different ``name`` returns 400.
    Delete the skill and register it again to rename it.
    """
    normalized_path = normalize_skill_path(skill_path)

    # Set audit action for skill update
    set_audit_action(
        http_request,
        "update",
        "skill",
        resource_id=normalized_path,
        description=f"Update skill {request.name}",
    )

    service = get_skill_service()

    # Check ownership
    existing = await service.get_skill(normalized_path)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    if not _user_can_modify_skill(existing, user_context):
        # A caller who cannot read the skill gets the same 404 as for a missing one.
        _require_readable_skill(existing, user_context, normalized_path)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    # A skill's path and its search and access records derive from its name, so a
    # rename is a delete and a new registration, never an update.
    if request.name != existing.name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"A skill cannot be renamed (it is registered as '{existing.name}'). "
                "Delete it and register it again under the new name."
            ),
        )

    # The global_credentials scheme uses the server's shared GitHub token; only
    # admins may set (or switch a skill to) it. Only gate when the update
    # actually requests global_credentials, so non-admins can still edit skills
    # that use their own credentials.
    if "auth_scheme" in request.model_fields_set:
        _require_admin_for_global_credentials(user_context, request.auth_scheme)

    # Guard against repointing a global_credentials skill at a new URL without
    # admin authorization. The auth_scheme gate above only fires when the scheme
    # is changed; without this, a non-admin owner of an existing
    # global_credentials skill could aim the server's shared GitHub token at an
    # arbitrary (e.g. private) repository by changing only skill_md_url.
    effective_scheme = (
        request.auth_scheme
        if "auth_scheme" in request.model_fields_set
        else getattr(existing, "auth_scheme", "none")
    )
    if effective_scheme == "global_credentials" and "skill_md_url" in request.model_fields_set:
        new_url = str(request.skill_md_url)
        if new_url != str(getattr(existing, "skill_md_url", "")):
            _require_admin_for_global_credentials(user_context, "global_credentials")

    # Registration gate check for update (admission control, issue #809)
    gate_result = await check_registration_gate(
        asset_type="skill",
        operation="update",
        source_api=f"/api/skills/{normalized_path}",
        registration_payload=request.model_dump(mode="json"),
        raw_headers=http_request.scope.get("headers", []),
    )
    if not gate_result.allowed:
        logger.warning(
            f"Registration gate denied skill update '{request.name}': {gate_result.error_message}"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Registration denied by policy gate: {gate_result.error_message}",
        )

    updates = request.model_dump(exclude_unset=True, mode="json")
    # Not a stored field: it asks this update to fetch the content again (#2200).
    accept_new_content = bool(updates.pop("accept_new_content", False))
    _keep_server_managed_tags(existing, updates)

    # Upstream custom headers are NOT settable on this general update (they are
    # accepted at create, mirroring the MCP-server update model's intentional
    # omission — see server_update_models.py). Drop them from the update payload so
    # a PUT carrying `custom_headers` can neither (a) bypass the create-path
    # validation (reserved-name block + count cap) nor (b) persist PLAINTEXT header
    # values straight into storage via $set (custom_headers_encrypted would be left
    # untouched, so it would also be a silent egress no-op). Header rotation after
    # create goes through the dedicated PATCH /skills/{path}/upstream-headers
    # endpoint (update_skill_upstream_headers).
    for _hdr_field in (
        "custom_headers",
        "custom_headers_encrypted",
        "custom_header_names",
        "custom_header_overridable_names",
    ):
        updates.pop(_hdr_field, None)

    # Lifecycle status change requires change_lifecycle_status (Issue #1330).
    if "status" in updates:
        old_status = (getattr(existing, "status", None) or "active").lower()
        new_status = (updates.get("status") or "active").lower()
        if new_status != old_status and not user_can_change_lifecycle_status(
            existing.name, user_context
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"You do not have permission to change the lifecycle status of "
                    f"{existing.name}. This action requires the 'change_lifecycle_status' "
                    f"permission, which is typically granted to admins."
                ),
            )

    # Convert raw metadata dict to SkillMetadata structure for consistent storage
    if "metadata" in updates and updates["metadata"] is not None:
        raw_meta = updates["metadata"]
        updates["metadata"] = SkillMetadata(
            author=raw_meta.get("author"),
            version=raw_meta.get("version"),
            extra={k: v for k, v in raw_meta.items() if k not in ("author", "version")},
        ).model_dump(mode="json")

    # Encrypt credential if provided on update
    auth_credential = updates.pop("auth_credential", None)
    auth_scheme = updates.get("auth_scheme", existing.auth_scheme)
    if auth_credential and auth_scheme not in ("none", "global_credentials"):
        from ..utils.credential_encryption import encrypt_credential

        updates["auth_credential_encrypted"] = encrypt_credential(auth_credential)
        updates["credential_updated_at"] = datetime.now(UTC).isoformat()
    elif auth_scheme in ("none", "global_credentials"):
        updates["auth_credential_encrypted"] = None
        updates["auth_header_name"] = None
        updates["credential_updated_at"] = None
    else:
        _clear_credential_on_host_change(existing, updates)

    fetched_files: dict[str, bytes] = {}
    try:
        updated = await service.update_skill(
            normalized_path,
            updates,
            existing=existing,
            accept_new_content=accept_new_content,
            fetched_files=fetched_files,
        )
    except SkillUrlValidationError as e:
        # A fixed message: the reason can carry transport details of a private source.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Could not update skill source"
        ) from e
    except SkillRefreshInProgressError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except SkillValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except SkillAlreadyExistsError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except AssetIdConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Skill with id '{e.asset_id}' already exists",
        ) from e

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    if fetched_files:
        await _after_content_refresh(existing, updated, fetched_files, user_context, service)
    return updated


@router.patch(
    "/{skill_path:path}/upstream-headers",
    response_model=SkillCard,
    response_model_exclude=_SKILL_CARD_EXCLUDE,
    summary="Rotate a skill's upstream proxy headers",
)
async def update_skill_upstream_headers(
    http_request: Request,
    body: UpstreamHeadersUpdateRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> SkillCard:
    """Replace a skill's upstream custom headers (the proxy-hop credentials).

    Dedicated, narrowly-scoped mutation surface -- the mirror of PATCH
    /servers/{path}/auth-credential -- so headers can be rotated after create
    without re-registering, while the general PUT stays free of plaintext-secret
    handling. Owner-or-admin + the modify_skill scope, same as PUT. An empty
    ``custom_headers`` list clears all upstream headers. Fails with 400 on any
    policy violation (reserved name, count cap, fixed Authorization, ...).
    """
    normalized_path = normalize_skill_path(skill_path)
    set_audit_action(
        http_request,
        "update",
        "skill_upstream_headers",
        resource_id=normalized_path,
        description=f"Rotate upstream headers for skill {normalized_path}",
    )

    service = get_skill_service()
    existing = await service.get_skill(normalized_path)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )
    if not _user_can_modify_skill(existing, user_context):
        # A caller who cannot read the skill gets the same 404 as for a missing one.
        _require_readable_skill(existing, user_context, normalized_path)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    from ..utils.credential_encryption import build_custom_headers_storage_fields

    # Pass the existing ciphertext so a blank submitted value preserves the stored
    # secret (write-only value convention, same as the 3LO client_secret and the
    # MCP-server custom-header edit path).
    existing_encrypted = [
        h.model_dump() if hasattr(h, "model_dump") else dict(h)
        for h in (existing.custom_headers_encrypted or [])
    ]
    try:
        updates = build_custom_headers_storage_fields(
            body.custom_headers, existing_encrypted=existing_encrypted
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    updated = await service.update_skill(normalized_path, updates)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )
    return updated


@router.delete(
    "/{skill_path:path}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a skill"
)
async def delete_skill(
    http_request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> None:
    """Delete a skill from the registry."""
    normalized_path = normalize_skill_path(skill_path)

    # Set audit action for skill deletion
    set_audit_action(
        http_request,
        "delete",
        "skill",
        resource_id=normalized_path,
        description=f"Delete skill at {normalized_path}",
    )

    service = get_skill_service()

    # Check ownership
    existing = await service.get_skill(normalized_path)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    if not _user_can_modify_skill(existing, user_context, action="delete"):
        # A caller who cannot read the skill gets the same 404 as for a missing one.
        _require_readable_skill(existing, user_context, normalized_path)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    success = await service.delete_skill(normalized_path)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    _run_in_background(
        send_registration_webhook(
            event_type="deletion",
            registration_type="skill",
            card_data=strip_mcp_frontmatter(existing.model_dump(mode="json")),
            performed_by=user_context.get("username"),
        )
    )


@router.post("/{skill_path:path}/toggle", response_model=dict, summary="Toggle skill enabled state")
async def toggle_skill(
    http_request: Request,
    request: ToggleStateRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Toggle a skill's enabled state."""
    normalized_path = normalize_skill_path(skill_path)

    # Set audit action for skill toggle
    set_audit_action(
        http_request,
        "toggle",
        "skill",
        resource_id=normalized_path,
        description=f"Toggle skill to {request.enabled}",
    )

    service = get_skill_service()

    # Check ownership
    existing = await service.get_skill(normalized_path)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    if not _user_can_modify_skill(existing, user_context, action="toggle"):
        # A caller who cannot read the skill gets the same 404 as for a missing one.
        _require_readable_skill(existing, user_context, normalized_path)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    success = await service.toggle_skill(normalized_path, request.enabled)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    return {"path": normalized_path, "is_enabled": request.enabled}


@router.post("/{skill_path:path}/rate", response_model=dict, summary="Rate a skill")
async def rate_skill(
    http_request: Request,
    rating_request: RatingRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    skill_path: str = Path(..., description="Skill path or name"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Submit a rating for a skill.

    Users can rate skills from 1-5 stars. Each user can only have one
    rating per skill - submitting a new rating updates the previous one.
    """
    normalized_path = normalize_skill_path(skill_path)

    # Set audit action for skill rating
    set_audit_action(
        http_request,
        "rate",
        "skill",
        resource_id=normalized_path,
        description=f"Rate skill with {rating_request.rating}",
    )

    service = get_skill_service()

    # Check skill exists and user has access
    skill = await service.get_skill(normalized_path)
    if not skill:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )

    _require_readable_skill(skill, user_context, normalized_path)
    if not _user_can_access_skill(skill, user_context):
        logger.warning(
            f"User {user_context.get('username')} attempted to rate skill "
            f"{normalized_path} without permission"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="You do not have access to this skill"
        )

    rater = rater_for_request(user_context, normalized_path)
    try:
        avg_rating = await service.update_rating(normalized_path, rater, rating_request.rating)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    return {
        "message": "Rating added successfully",
        "average_rating": avg_rating,
    }


# Helper functions


def _log_task_exception(task: asyncio.Task) -> None:
    """Done-callback that surfaces unhandled exceptions from background tasks.

    Without this, exceptions raised inside ``asyncio.create_task(...)``
    fire-and-forget calls are only visible when the garbage collector
    finalises the task, which is too late for production debugging.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Background task failed: %s", exc, exc_info=exc)


def _run_in_background(
    coro: Coroutine[Any, Any, Any],
) -> None:
    """Run a coroutine without awaiting it, keeping the task alive and logged.

    Args:
        coro: Coroutine to schedule on the running loop.
    """
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    task.add_done_callback(_log_task_exception)


async def _record_skill_md_gone(
    service: SkillService,
    skill_path: str,
) -> None:
    """Record a skill unhealthy after its SKILL.md URL answered 404 or 410.

    Awaited rather than backgrounded so a shutdown cannot drop the write. A
    failed write is logged and the caller still gets the original 502.

    Args:
        service: Skill service that owns the write.
        skill_path: Normalized skill path.
    """
    try:
        await service.record_skill_health(skill_path, healthy=False)
    except SkillServiceError:
        logger.exception("Failed to record unhealthy status for skill %s", skill_path)


def _require_readable_skill(
    skill: SkillCard,
    user_context: dict,
    normalized_path: str,
) -> None:
    """Raise the same 404 as a missing skill when the caller may not read this one.

    A skill the caller cannot read and a skill that does not exist get the same
    answer. A route that needs more than read access checks that separately and
    may answer 403, since the caller can already see the skill.

    Args:
        skill: The stored skill.
        user_context: The authenticated caller.
        normalized_path: The skill path, for the error detail.

    Raises:
        HTTPException: 404 when the caller may not read the skill.
    """
    if not _user_can_read_skill(skill, user_context):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill not found: {normalized_path}"
        )


def _user_can_read_skill(
    skill: SkillCard,
    user_context: dict,
) -> bool:
    """Check if the caller may read ``skill`` on a READ path.

    Admins and holders of the read-only ``view_all`` permission (issue #2099)
    may read every skill. Everyone else gets exactly ``_user_can_access_skill``.
    """
    if can_skip_read_visibility(user_context):
        return True
    return _user_can_access_skill(skill, user_context)


def _user_can_access_skill(
    skill: SkillCard,
    user_context: dict,
) -> bool:
    """Check if the caller may read ``skill``.

    Used directly by WRITE and side-effect paths (rate, the health check that
    records health), which must not honor ``view_all``. Read routes go through
    ``_user_can_read_skill`` instead.

    Two-layer gate, matching the list path
    (``SkillService.list_skills_for_user``) and the semantic-search skill branch:
    first the type-level ``list_skills`` discovery grant, then the per-record
    visibility check. A caller with no ``list_skills`` grant discovers zero
    skills -- including public ones -- so the single-record read routes cannot be
    used to enumerate or fetch skills outside the caller's discovery scope.
    Admins bypass both layers via ``user_has_asset_permission``.
    """
    # Discovery gate FIRST (list_skills), parity with list_skills_for_user and
    # the search_routes skill branch. Fails closed: a caller without the grant is
    # denied before any per-record visibility branch (which defaults to PUBLIC).
    if not user_has_asset_permission("skill", "list", skill.name, user_context):
        return False

    if user_context.get("is_admin"):
        return True

    visibility = skill.visibility

    if visibility == VisibilityEnum.PUBLIC:
        return True

    if visibility == VisibilityEnum.PRIVATE:
        return is_owner(skill, user_context, entity_type="skill", action="read")

    if visibility == VisibilityEnum.GROUP:
        user_groups = set(user_context.get("groups", []))
        return bool(user_groups & set(skill.allowed_groups))

    return False


def _user_can_modify_skill(
    skill: SkillCard,
    user_context: dict,
    action: str = "modify",
) -> bool:
    """Check if the caller may perform a mutating ``action`` on ``skill``.

    Dual gate: the caller must hold the canonical per-resource scope for this
    action (``modify_skill`` / ``delete_skill`` / ``toggle_skill`` for the skill
    name, or ``["all"]``) AND be an admin or the skill's owner. Previously this
    was owner-or-admin ONLY, which silently ignored the seeded/grantable
    skill-mutation scopes (they were inert). Admins bypass both checks via
    ``user_has_asset_permission``.

    The scope half brings skills to parity with every other family (all require
    the canonical scope). For modify and delete the model is now uniform across
    servers/agents/skills/custom entities (``scope AND (admin OR owner)``). The
    one remaining divergence is TOGGLE: agent/server toggle admit a non-owner
    holding an ``accessible_*`` (list-scope) grant, whereas skill toggle is
    owner-only (skills have no ``accessible_skills`` toggle path). That toggle
    non-uniformity is tracked as a follow-up; skills are stricter there, which is
    fail-safe (over-deny, never over-grant).

    Args:
        skill: The skill being mutated.
        user_context: The authenticated request context.
        action: The logical mutation (``modify``/``delete``/``toggle``).

    Returns:
        True if both the scope check and the owner/admin check pass.
    """
    if not user_has_asset_permission("skill", action, skill.name, user_context):
        return False

    return is_owner_or_admin(skill, user_context, entity_type="skill", action=action)


async def _perform_skill_security_scan_on_registration(
    skill: SkillCard,
    service,
) -> None:
    """Perform security scan on newly registered skill.

    Mirrors the MCP server registration scan pattern:
    - Builds auth headers from the skill's encrypted credential
    - Passes headers to the scanner for authenticated downloads
    - Adds security-pending tag if scan fails
    - Disables skill if configured and scan fails
    - All scan failures are non-fatal and logged but not raised.

    Args:
        skill: The registered skill card
        service: The skill service instance
    """
    from ..services.skill_scanner import skill_scanner_service

    config = skill_scanner_service.get_scan_config()

    if not config.enabled or not config.scan_on_registration:
        logger.info("Skill security scanning disabled, skipping")
        return

    logger.info(f"Performing security scan for skill: {skill.path}")

    try:
        raw_url, fetch_headers = await _build_skill_fetch_request(
            str(skill.skill_md_raw_url or skill.skill_md_url),
            skill,
        )

        result = await skill_scanner_service.scan_skill(
            skill_path=skill.path,
            skill_md_url=raw_url,
            headers=fetch_headers or None,
        )

        auto_disabled = False
        if not result.is_safe:
            # Tag independently of blocking, as the server and agent paths do.
            # While the tag was nested under block_unsafe_skills, turning blocking
            # off left an unsafe skill both enabled and unlabelled.
            if config.add_security_pending_tag:
                current_tags = skill.tags or []
                if "security-pending" not in current_tags:
                    skill.tags = current_tags + ["security-pending"]
                    await service.update_skill(skill.path, {"tags": skill.tags})

            # A scan that could not complete is not an unsafe verdict: scan_skill()
            # reports is_safe=False with zero findings when it raises, so blocking
            # on it would disable a skill the scanner never assessed — a skill whose
            # SKILL.md merely failed to download, say. Operators who want strictly
            # fail-closed registration can opt back in with block_on_scan_failure.
            if config.block_unsafe_skills and (
                not result.scan_failed or config.block_on_scan_failure
            ):
                logger.warning(f"Disabling unsafe skill: {skill.path}")
                await service.toggle_skill(skill.path, enabled=False)
                auto_disabled = True

        # scan_complete webhook (Issue #1330): safe or unsafe path.
        fire_scan_complete_event(
            skill.model_dump(),
            result,  # type: ignore[arg-type]  # SkillSecurityScanResult is structurally handled by the shared scan-complete emitter
            auto_disabled=auto_disabled,
            registration_type="skill",
        )

    except Exception as e:
        logger.error(f"Security scan failed for skill {skill.path}: {e}")
        if config.add_security_pending_tag:
            try:
                current_tags = skill.tags or []
                if "security-pending" not in current_tags:
                    skill.tags = current_tags + ["security-pending"]
                    await service.update_skill(skill.path, {"tags": skill.tags})
            except Exception as tag_err:
                logger.error(f"Failed to add security-pending tag: {tag_err}")
        # Still notify consumers so they are not left polling.
        fire_scan_complete_event(
            skill.model_dump(),
            None,
            scan_error=f"{type(e).__name__}: {e}",
            registration_type="skill",
        )
