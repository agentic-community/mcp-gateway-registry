"""
Service layer for skill management.

Simplified design:
- No in-memory state duplication
- Database as source of truth
- SKILL.md URL validation on registration
"""

import asyncio
import hashlib
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import (
    Any,
)
from urllib.parse import urlparse, urlsplit

import httpx

from ..auth.ownership import (
    is_owner,
    strip_owner_fields,
)
from ..common.log_redaction import redact_url
from ..core.config import settings
from ..core.metrics import ASSET_ID_CONFLICT_TOTAL
from ..exceptions import (
    AssetIdConflictError,
    SkillContentDriftError,
    SkillRefreshInProgressError,
    SkillUrlValidationError,
    SkillValidationError,
    UrlValidationError,
)
from ..repositories.factory import (
    get_search_repository,
    get_skill_repository,
)
from ..repositories.interfaces import (
    SearchRepositoryBase,
    SkillRepositoryBase,
)
from ..schemas.proxy_mixin import (
    clear_upstream_headers_on_repoint,
    validate_and_pin_proxy_target,
)
from ..schemas.skill_models import (
    MAX_SKILL_TOOLS,
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillInfo,
    SkillMcpManifest,
    SkillMcpManifestList,
    SkillMcpStatus,
    SkillMetadata,
    SkillRegistrationRequest,
    SkillResource,
    SkillResourceManifest,
    ToolReference,
    VisibilityEnum,
)
from ..utils.path_utils import normalize_skill_path
from ..utils.url_guard import (
    guarded_async_client,
)
from ..utils.url_guard import (
    validate_url as _validate_url_guard,
)
from ..utils.url_utils import (
    GIT_COMMIT_SHA_PATTERN,
    extract_repository_url,
    skill_md_folder_name,
    translate_skill_url,
)
from ._asset_id import resolve_asset_id
from .github_auth import github_auth_provider as _github_auth
from .rating_service import Rater
from .security_pending import (
    SECURITY_PENDING_TAG,
    tags_after_passing_scan,
)
from .skill_frontmatter import (
    extract_skill_md_metadata,
    parse_frontmatter_for_mcp,
    read_registration_frontmatter,
)
from .skill_mcp import (
    baseline_gaps,
    frontmatter_serve_problem,
    mcp_manifest_from_doc,
    mcp_skip_reason_key,
    mcp_skip_reason_text,
)
from .skill_mcp import problem_text as _problem_text
from .visibility import can_skip_read_visibility

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Fields the MCP manifests list and status read from each skill document.
MCP_MANIFEST_FIELDS: list[str] = [
    "name",
    "tags",
    "is_enabled",
    "resource_manifest",
    "content_integrity",
    "skill_md_content",
]


# Constants
URL_VALIDATION_TIMEOUT: int = 10
# Matches the ``version`` limit on SkillRegistrationRequest.
MAX_SKILL_VERSION_CHARS: int = 32
# Longest name quoted back in a frontmatter validation error.
MAX_REPORTED_NAME_CHARS: int = 64

# Upper bound on GitLab tree-API pages fetched during resource discovery, so a
# server that keeps echoing the x-next-page header cannot loop indefinitely.
MAX_GITLAB_TREE_PAGES: int = 100

# Statuses meaning the server does not support HEAD on this URL. The health
# check retries these with a GET whose body it never reads.
HEAD_UNSUPPORTED_STATUSES: frozenset[int] = frozenset({405, 501})

# Upstream statuses that mean SKILL.md is gone rather than briefly unreachable.
# Only these, or a blocked URL, are stored as unhealthy (issue #1952).
SKILL_MD_GONE_STATUSES: frozenset[int] = frozenset({404, 410})

# Tag the drift check adds when a served file no longer matches its baseline.
CONTENT_DRIFTED_TAG: str = "content-drifted"

# Bounds on what one content fetch may read (issue #2200). They match the MCP
# Skills extension's listing limits, so a skill the registry accepts can also be
# listed by the extension.
SKILL_FETCH_MAX_FILES: int = 512
SKILL_FETCH_MAX_TOTAL_BYTES: int = 16 * 1024 * 1024
SKILL_FETCH_MAX_FILE_BYTES: int = 5 * 1024 * 1024

# A scan of a baseline that started longer ago than this is treated as lost
# (for example, the process restarted), so the owner may accept content again.
SKILL_SCAN_STALE_SECONDS: int = 900

# Scan states of one content baseline. See ContentIntegrity.scan_status.
SCAN_STATUS_PENDING: str = "pending"
SCAN_STATUS_PASSED: str = "passed"
SCAN_STATUS_FAILED: str = "failed"
SCAN_STATUS_NOT_SCANNED: str = "not_scanned"
SCAN_STATUS_REVIEWED: str = "reviewed"
HELD_SCAN_STATUSES: frozenset[str] = frozenset({SCAN_STATUS_PENDING, SCAN_STATUS_FAILED})

# Headers that may follow a skill fetch to a different origin on a redirect.
# Everything else (Authorization, PRIVATE-TOKEN, a custom auth_header_name) is
# dropped, because httpx itself strips only Authorization.
REDIRECT_SAFE_HEADERS: frozenset[str] = frozenset(
    {"accept", "accept-encoding", "user-agent", "connection", "host"}
)

# Request extension that carries the origin of the first request of a fetch
# across its redirects.
_ORIGIN_EXTENSION: str = "skill_fetch_origin"


def _url_origin(
    url: str,
) -> str:
    """Return scheme://host:port of a URL, lower-cased, with the default port filled in."""
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return f"{scheme}://{host}:{port}"


async def _drop_credentials_on_cross_origin(
    request: httpx.Request,
) -> None:
    """Request hook: strip credential headers once a redirect leaves the first origin.

    httpx copies request extensions onto each redirect request, so the origin
    recorded on the first request is still known on every later hop. Runs
    before the guarded transport pins the host, so ``request.url`` still holds
    the hostname.
    """
    origin = _url_origin(str(request.url))
    first_origin = request.extensions.get(_ORIGIN_EXTENSION)
    if first_origin is None:
        request.extensions[_ORIGIN_EXTENSION] = origin
        return
    if origin == first_origin:
        return
    dropped = [name for name in request.headers if name.lower() not in REDIRECT_SAFE_HEADERS]
    for name in dropped:
        del request.headers[name]
    if dropped:
        logger.info(
            "Dropped %d header(s) on a redirect from %s to %s", len(dropped), first_origin, origin
        )


def _skill_fetch_client(
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Guarded client for skill fetches that never carries credentials across origins."""
    client = guarded_async_client(**kwargs)
    client.event_hooks = {"request": [_drop_credentials_on_cross_origin], "response": []}
    return client


def _is_safe_url(
    url: str,
) -> bool:
    """Check if a URL is safe to fetch (SSRF protection).

    Thin boolean wrapper over the shared hardened guard
    (:func:`registry.utils.url_guard.validate_url`) so this pre-check gains
    IPv4-mapped-IPv6 unwrapping, multicast/unspecified blocking, and consistent
    fail-closed semantics. Only hosts explicitly configured in the operator
    bypass allowlist (``settings.github_extra_hosts``, e.g. GHES on a private
    network) skip the private-IP block; built-in public forge domains are
    IP-validated like any other host.

    The actual fetch is additionally protected by the pinned guarded client, so
    a host that passes here cannot rebind to a private IP before the connect.

    Args:
        url: URL to validate

    Returns:
        True if the URL is safe to fetch, False otherwise
    """
    try:
        _validate_url_guard(url)
        return True
    except UrlValidationError as e:
        logger.warning("SSRF protection: %s", e)
        return False
    except Exception as e:  # pragma: no cover - defensive, fail closed
        logger.warning("SSRF protection: Error validating URL: %s", e)
        return False


def _unsafe_redirect_target(
    response: httpx.Response,
) -> str | None:
    """Return the first redirect hop that fails SSRF validation, else None.

    Only real redirects are examined. ``response.url`` cannot be used for this:
    the guarded transport pins every request to a validated IP by rewriting the
    URL host (``url_guard._rewrite_to_pinned_ip``), so ``response.url`` differs
    from the requested URL on EVERY fetch and reads as an IP literal. Comparing
    it rejected SKILL.md fetches from forges whose hostname is allowlisted via
    ``github_extra_hosts`` but resolves to a private address -- no redirect
    involved (issue #1740).

    Identity, not the pinned address, is what needs checking. The transport
    preserves the intended hostname in the ``Host`` header and the
    ``sni_hostname`` extension, so each hop is validated under the name the
    server was asked for. A hop whose host was already an IP literal (no
    rewrite, so no ``Host`` override) is validated as-is.

    This is defense in depth: the transport itself validates, resolves, and pins
    every hop including redirects, so a redirect to a denied address raises
    UrlValidationError before any connect. This adds a second, independent check
    that the redirect CHAIN stayed within policy.

    Args:
        response: The completed httpx response, possibly with a redirect history.

    Returns:
        The offending URL (identity form) if a hop fails validation, else None.
    """
    if not response.history:
        return None

    for hop in (*response.history, response):
        request = hop.request
        # Recover the pre-pinning identity the transport stashed; fall back to
        # the request URL when no rewrite happened (literal-IP targets).
        hostname = request.extensions.get("sni_hostname") or request.headers.get("host")
        identity_url = str(request.url)
        if hostname:
            host_only = str(hostname).rsplit(":", 1)[0] if ":" in str(hostname) else str(hostname)
            identity_url = str(request.url.copy_with(host=host_only))
        if not _is_safe_url(identity_url):
            return identity_url
    return None


def _append_page_param(
    url: str,
    page: str,
) -> str:
    """Append or replace the page query parameter on a URL."""
    if re.search(r"(?<![a-z_])page=\d+", url):
        return re.sub(r"(?<![a-z_])page=\d+", f"page={page}", url)
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}page={page}"


def _build_fetch_headers(
    url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Build fetch URL and auth headers for a SKILL.md request.

    For GitLab URLs with credentials, translates /-/raw/ web URLs to
    API v4 endpoints that accept PRIVATE-TOKEN headers.

    Returns (fetch_url, headers) tuple.
    """
    headers: dict[str, str] = {}
    fetch_url = url

    if auth_scheme in ("none", "global_credentials") or not auth_credential:
        return fetch_url, headers

    if auth_scheme == "bearer":
        header_name = auth_header_name or "Authorization"
        headers[header_name] = f"Bearer {auth_credential}"
    elif auth_scheme == "api_key":
        header_name = auth_header_name or "PRIVATE-TOKEN"
        headers[header_name] = auth_credential

    if headers:
        try:
            from ..utils.gitlab_url_utils import (
                parse_gitlab_url,
                translate_gitlab_to_api_url,
            )

            if parse_gitlab_url(url):
                api_url = translate_gitlab_to_api_url(url)
                if api_url:
                    fetch_url = api_url
        except ImportError:
            pass

    return fetch_url, headers


_RESOURCE_TYPE_MAP: dict[str, str] = {
    "references": "reference",
    "scripts": "script",
    "agents": "agent",
    "assets": "asset",
}

_LANG_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".sh": "shell",
    ".bash": "shell",
    ".js": "javascript",
    ".ts": "typescript",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".json": "json",
}


# SKILL.md URL path patterns. Public GitHub blob and raw URLs differ;
# enterprise GitHub instances mirror the public path layout.
_BLOB_PATH_PATTERN = re.compile(r"^/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")
_RAW_PATH_PATTERN = re.compile(r"^/([^/]+)/([^/]+)/refs/heads/([^/]+)/(.+)$")
# A raw URL pinned to a commit has the SHA where refs/heads/{branch} would be.
_RAW_COMMIT_PATH_PATTERN = re.compile(rf"^/([^/]+)/([^/]+)/({GIT_COMMIT_SHA_PATTERN})/(.+)$")


def _api_base_for_skill_host(
    hostname: str,
) -> str | None:
    """Map a SKILL.md hostname (raw or blob, public or GHES) to its REST API base.

    Public GitHub maps to https://api.github.com.  GHES maps to the
    configured ``settings.github_api_base_url`` only when the configured
    host matches the SKILL.md host (modulo the optional ``raw.`` prefix).

    Returns None when the hostname is not a recognised GitHub instance.
    """
    hostname_lower = hostname.lower()
    if hostname_lower in ("github.com", "raw.githubusercontent.com"):
        return "https://api.github.com"

    if "github" not in hostname_lower:
        return None

    skill_host = hostname_lower[4:] if hostname_lower.startswith("raw.") else hostname_lower
    configured = settings.github_api_base_url.rstrip("/")
    configured_host = (urlparse(configured).hostname or "").lower()
    if configured_host and configured_host == skill_host:
        return configured

    return None


def _resolve_tree_api(
    skill_md_url: str,
) -> tuple[str, str, str, str] | None:
    """Resolve the GitHub/GHES Trees API endpoint for a SKILL.md URL.

    Parses both blob-style URLs (``github.com/{owner}/{repo}/blob/{ref}/...``)
    and raw-content URLs (``raw.githubusercontent.com/{owner}/{repo}/refs/heads/{ref}/...``,
    or ``.../{owner}/{repo}/{commit sha}/...`` for a URL pinned to a commit),
    plus the corresponding GHES variants.

    Returns:
        (tree_api_url, encoded_project, ref, skill_dir) when the URL is a
        recognised GitHub/GHES SKILL.md URL, else None.

        - ``tree_api_url``: full Trees API URL with ``recursive=1``.
        - ``encoded_project``: ``{owner}/{repo}`` (kept for backward compat
          with the documented contract; GitHub's API uses owner+repo
          separately so callers can ignore this).
        - ``ref``: branch name or commit SHA resolved from the SKILL.md URL.
        - ``skill_dir``: directory portion of the path leading up to
          ``SKILL.md`` (``""`` when SKILL.md is at the repo root).
    """
    # Try GitLab translation first (Meraki: defensive import so removing
    # gitlab_url_utils leaves upstream features fully functional for GitHub).
    try:
        from ..utils.gitlab_url_utils import translate_gitlab_tree_api_url

        gitlab_result = translate_gitlab_tree_api_url(skill_md_url)
        if gitlab_result is not None:
            return gitlab_result
    except ImportError:
        pass

    # Fall through to upstream GitHub / GHES handling.
    parsed = urlparse(skill_md_url)
    hostname = parsed.hostname or ""
    if not hostname:
        return None

    match = (
        _BLOB_PATH_PATTERN.match(parsed.path)
        or _RAW_PATH_PATTERN.match(parsed.path)
        or _RAW_COMMIT_PATH_PATTERN.match(parsed.path)
    )
    if not match:
        return None

    owner, repo, ref, file_path = match.groups()
    skill_dir = file_path.rsplit("/", 1)[0] if "/" in file_path else ""

    api_base = _api_base_for_skill_host(hostname)
    if not api_base:
        return None

    tree_url = f"{api_base}/repos/{owner}/{repo}/git/trees/{ref}?recursive=1"
    return tree_url, f"{owner}/{repo}", ref, skill_dir


# Files that live in the skill folder but should never be classified as
# resources (the SKILL.md itself, plus standard repo metadata).
_SKILL_DIR_EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {
        "SKILL.MD",
        "README.MD",
        "LICENSE",
        "LICENSE.TXT",
        "LICENSE.MD",
    }
)


def _classify_resource(
    path: str,
    skill_dir: str,
) -> str | None:
    """Classify a file's resource type given its repo-relative path.

    Two-tier classification:
      1. Subfolder convention (Anthropic style): if the immediate parent
         directory is one of references/scripts/agents/assets, use that.
      2. Flat-skill fallback: when the file lives directly under
         ``skill_dir`` (no recognised subfolder), classify by extension:
         ``.py``/``.sh``/``.bash``/``.js``/``.ts`` -> script,
         ``.md``/``.txt``/``.rst``                 -> reference,
         everything else                           -> asset.

    Returns None when the file should be excluded from the manifest
    (e.g. nested test/ directories or build outputs that don't fit the
    convention).
    """
    parts = path.split("/")

    # Subfolder convention -- works regardless of nesting depth.
    if len(parts) >= 2:
        subdir = parts[-2]
        resource_type = _RESOURCE_TYPE_MAP.get(subdir)
        if resource_type:
            return resource_type

    # Flat-skill fallback: only files DIRECTLY under skill_dir qualify.
    # We don't want to vacuum up nested test/, build/, __pycache__/ trees.
    parent = "/".join(parts[:-1])
    if parent != skill_dir:
        return None

    name = parts[-1]
    if "." not in name:
        return None
    ext = "." + name.rsplit(".", 1)[-1].lower()

    if ext in {".py", ".sh", ".bash", ".js", ".ts"}:
        return "script"
    if ext in {".md", ".txt", ".rst"}:
        return "reference"
    return "asset"


def _bucket_for_type(
    manifest: "SkillResourceManifest",
    resource_type: str,
) -> "list[SkillResource] | None":
    """Return the manifest list corresponding to a resource type."""
    attr = "references" if resource_type == "reference" else f"{resource_type}s"
    return getattr(manifest, attr, None)


async def _discover_skill_resources(
    skill_md_url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> "SkillResourceManifest | None":
    """Discover companion resource files in the skill directory.

    Calls the hosting platform's tree/directory listing API (currently
    GitHub / GHES via :func:`_resolve_tree_api`) to find files alongside
    SKILL.md and classifies them into the resource manifest.

    Classification falls back to extension-based heuristics for skills
    that keep all files at the skill root (no references/ scripts/ etc.
    subfolders).  See :func:`_classify_resource`.

    Returns None when the platform is not recognised, the tree fetch
    fails, or no files classify as resources.
    """
    from ..schemas.skill_models import SkillResource, SkillResourceManifest

    tree_info = _resolve_tree_api(skill_md_url)
    if not tree_info:
        logger.debug(
            "Cannot derive tree API URL from %s — skipping resource discovery",
            redact_url(skill_md_url),
        )
        return None

    tree_url, _encoded_project, _ref, skill_dir = tree_info
    skill_dir_prefix = skill_dir + "/" if skill_dir else ""
    _, headers = _build_fetch_headers(tree_url, auth_scheme, auth_credential, auth_header_name)

    try:
        async with _skill_fetch_client(timeout=15.0) as client:
            # Merge global GitHub auth headers (PAT / GitHub App) so private
            # repos and rate-limited public repos work -- but only when the
            # caller is authorized to use the shared identity (global_credentials).
            github_headers = await _github_auth.get_auth_headers(
                tree_url,
                allow_global_credentials=(auth_scheme == "global_credentials"),
            )
            merged_headers = {**github_headers, **headers}
            resp = await client.get(tree_url, headers=merged_headers)
            if resp.status_code >= 400:
                logger.warning(
                    "Resource discovery failed: HTTP %s for %s",
                    resp.status_code,
                    redact_url(tree_url),
                )
                return None
            payload = resp.json()

            # GitLab tree API returns a bare JSON array and paginates via
            # the x-next-page response header. Fetch remaining pages.
            if isinstance(payload, list):
                next_page = resp.headers.get("x-next-page", "")
                pages_fetched = 0
                while next_page and pages_fetched < MAX_GITLAB_TREE_PAGES:
                    page_url = _append_page_param(tree_url, next_page)
                    resp = await client.get(page_url, headers=merged_headers)
                    if resp.status_code >= 400:
                        break
                    page_payload = resp.json()
                    if not isinstance(page_payload, list):
                        break
                    payload.extend(page_payload)
                    pages_fetched += 1
                    next_page = resp.headers.get("x-next-page", "")
                if next_page:
                    logger.warning(
                        "GitLab tree pagination hit %s-page cap for %s; results may be incomplete",
                        MAX_GITLAB_TREE_PAGES,
                        tree_url,
                    )
    except Exception as e:
        logger.warning("Resource discovery error for %s: %s", redact_url(tree_url), e)
        return None

    # GitHub's Trees API returns {"sha": ..., "url": ..., "tree": [...], "truncated": bool}.
    # Extract the file list from the "tree" key; fall back to top-level list
    # so a future hosting-platform provider that returns a bare array still works.
    if isinstance(payload, dict):
        items = payload.get("tree")
        if payload.get("truncated"):
            logger.warning(
                "Trees API response truncated for %s; manifest may be incomplete",
                tree_url,
            )
    else:
        items = payload

    if not isinstance(items, list):
        return None

    manifest = SkillResourceManifest()
    for item in items:
        if item.get("type") != "blob":
            continue
        path = item.get("path", "")
        if not path:
            continue

        # Restrict to files inside the skill directory so we don't
        # surface unrelated repo content.
        if skill_dir_prefix and not path.startswith(skill_dir_prefix):
            continue

        # Skip the SKILL.md itself and standard repo metadata files.
        name = path.rsplit("/", 1)[-1]
        if name.upper() in _SKILL_DIR_EXCLUDED_FILENAMES:
            continue

        # Drop hidden files / directories (e.g. __pycache__/, .DS_Store)
        # WITHIN the skill folder. Don't reject parts of the path that
        # appear in skill_dir itself (e.g. ".claude/skills/usage-report"
        # is a perfectly valid skill location).
        relative_path = path[len(skill_dir_prefix) :] if path.startswith(skill_dir_prefix) else path
        if any(part.startswith(".") or part.startswith("__") for part in relative_path.split("/")):
            continue

        resource_type = _classify_resource(path, skill_dir)
        if not resource_type:
            continue

        ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""

        resource = SkillResource(
            path=relative_path,
            type=resource_type,
            size_bytes=item.get("size", 0),
            language=_LANG_BY_EXT.get(ext),
        )

        bucket = _bucket_for_type(manifest, resource_type)
        if bucket is not None:
            bucket.append(resource)

    total = (
        len(manifest.references)
        + len(manifest.scripts)
        + len(manifest.agents)
        + len(manifest.assets)
    )
    if total == 0:
        return None

    logger.info(
        "Discovered %d resources: %d references, %d scripts, %d agents, %d assets",
        total,
        len(manifest.references),
        len(manifest.scripts),
        len(manifest.agents),
        len(manifest.assets),
    )
    return manifest


async def _validate_skill_md_url(
    url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> dict[str, Any]:
    """Validate SKILL.md URL is accessible and get content hash.

    Args:
        url: URL to SKILL.md file
        auth_scheme: Authentication scheme (none, bearer, api_key)
        auth_credential: Plaintext credential for URL validation
        auth_header_name: Custom header name for the credential

    Returns:
        Dict with validation result and content hash

    Raises:
        SkillUrlValidationError: If URL is not accessible or fails SSRF check
    """
    if not _is_safe_url(url):
        raise SkillUrlValidationError(
            url, "URL failed SSRF validation - private/internal addresses are not allowed"
        )

    fetch_url, fetch_headers = _build_fetch_headers(
        url, auth_scheme, auth_credential, auth_header_name
    )

    try:
        async with _skill_fetch_client() as client:
            # The server's shared GitHub credentials are only attached when the
            # caller explicitly requested the (admin-gated) global_credentials
            # scheme. For every other scheme the caller's own credential (if
            # any) is used, so the shared identity never leaks.
            github_headers = await _github_auth.get_auth_headers(
                str(url),
                allow_global_credentials=(auth_scheme == "global_credentials"),
            )
            merged_headers = {**github_headers, **fetch_headers}
            response = await client.get(
                fetch_url,
                headers=merged_headers,
                follow_redirects=True,
                timeout=URL_VALIDATION_TIMEOUT,
            )

            unsafe_hop = _unsafe_redirect_target(response)
            if unsafe_hop is not None:
                logger.warning(
                    f"SSRF protection: Blocked redirect from {redact_url(url)} to unsafe URL {redact_url(unsafe_hop)}"
                )
                raise SkillUrlValidationError(url, f"Redirect to unsafe URL blocked: {unsafe_hop}")

            if response.status_code >= 400:
                raise SkillUrlValidationError(url, f"HTTP {response.status_code}")

            content_hash = hashlib.sha256(response.content).hexdigest()[:16]

            return {
                "valid": True,
                "content_version": content_hash,
                "content_updated_at": datetime.now(UTC),
            }

    except UrlValidationError as e:
        raise SkillUrlValidationError(
            url, "URL failed SSRF validation - private/internal addresses are not allowed"
        ) from e
    except httpx.RequestError as e:
        raise SkillUrlValidationError(url, str(e)) from e


async def _parse_skill_md_content(
    url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> dict[str, Any]:
    """Parse SKILL.md content and extract metadata.

    Fetches the SKILL.md file and extracts, through
    ``skill_frontmatter.extract_skill_md_metadata`` (the parser the SKILL.md
    viewer also uses):
    - name: From H1 heading or YAML frontmatter
    - description: From first paragraph or YAML frontmatter
    - version: From YAML frontmatter if present
    - tags: From YAML frontmatter if present

    Also translates GitHub URLs to raw content URLs.

    Args:
        url: URL to SKILL.md file (user-provided)

    Returns:
        Dict with parsed metadata including:
        - skill_md_url: Original user-provided URL
        - skill_md_raw_url: Translated raw URL for content fetching

    Raises:
        SkillUrlValidationError: If URL is not accessible
    """
    # Translate URL to get both user-provided and raw URL
    user_url, raw_url = translate_skill_url(url)

    # Extract the repository URL from the user-provided URL
    repository_url = extract_repository_url(url)

    # Normalize to string for further validation
    raw_url_str = str(raw_url)

    # Basic scheme/hostname validation before SSRF/IP checks
    parsed_raw = urlparse(raw_url_str)
    if parsed_raw.scheme not in {"http", "https"} or not parsed_raw.hostname:
        raise SkillUrlValidationError(url, "URL must use http/https scheme and include a hostname")

    # SSRF protection - check the raw URL we'll actually fetch
    if not _is_safe_url(raw_url_str):
        raise SkillUrlValidationError(
            url, "URL failed SSRF validation - private/internal addresses are not allowed"
        )

    try:
        async with _skill_fetch_client() as client:
            fetch_url, fetch_headers = _build_fetch_headers(
                raw_url_str,
                auth_scheme,
                auth_credential,
                auth_header_name,
            )
            if auth_scheme == "none":
                headers = fetch_headers
            elif auth_scheme == "global_credentials":
                headers = await _github_auth.get_auth_headers(
                    fetch_url, allow_global_credentials=True
                )
            else:
                # bearer / api_key: use only the caller-supplied credential.
                # The shared server identity is not attached for these schemes.
                headers = fetch_headers
            response = await client.get(
                fetch_url, headers=headers, follow_redirects=True, timeout=URL_VALIDATION_TIMEOUT
            )

            # SSRF protection: validate every hop of a real redirect chain
            unsafe_hop = _unsafe_redirect_target(response)
            if unsafe_hop is not None:
                logger.warning(
                    f"SSRF protection: Blocked redirect from {redact_url(raw_url)} to unsafe URL {redact_url(unsafe_hop)}"
                )
                raise SkillUrlValidationError(url, f"Redirect to unsafe URL blocked: {unsafe_hop}")

            if response.status_code >= 400:
                raise SkillUrlValidationError(url, f"HTTP {response.status_code}")

            result: dict[str, Any] = {
                "content_version": hashlib.sha256(response.content).hexdigest()[:16],
                "skill_md_url": user_url,
                "skill_md_raw_url": raw_url,
                "repository_url": repository_url,
            }

            result.update(await asyncio.to_thread(extract_skill_md_metadata, response.text))

            logger.info(
                f"Parsed SKILL.md from {redact_url(user_url)} (raw: {redact_url(raw_url)}): "
                f"name={result.get('name')}, has_description={bool(result.get('description'))}"
            )
            return result

    except UrlValidationError as e:
        raise SkillUrlValidationError(
            url, "URL failed SSRF validation - private/internal addresses are not allowed"
        ) from e
    except httpx.RequestError as e:
        raise SkillUrlValidationError(url, str(e)) from e


async def _probe_skill_md(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
) -> tuple[int, str | None]:
    """Request SKILL.md headers, falling back to GET when HEAD is unsupported.

    Some servers answer HEAD on a GET-only route with 405 (FastAPI does), which
    would mark a reachable SKILL.md unhealthy. The GET is streamed and its body
    never read. Both the status and the redirect check are taken while the
    response is open, so callers never handle a closed response.

    Args:
        client: Guarded HTTP client.
        url: Fetch URL with any auth query parameters applied.
        headers: Request headers.

    Returns:
        Tuple of (final HTTP status, first unsafe redirect hop or None).
    """
    response = await client.head(
        url,
        headers=headers,
        follow_redirects=True,
        timeout=URL_VALIDATION_TIMEOUT,
    )
    unsafe_hop = _unsafe_redirect_target(response)
    if unsafe_hop is not None or response.status_code not in HEAD_UNSUPPORTED_STATUSES:
        return response.status_code, unsafe_hop
    async with client.stream(
        "GET",
        url,
        headers=headers,
        follow_redirects=True,
        timeout=URL_VALIDATION_TIMEOUT,
    ) as get_response:
        return get_response.status_code, _unsafe_redirect_target(get_response)


async def _check_skill_health(
    url: str,
    auth_scheme: str = "none",
    auth_credential_encrypted: str | None = None,
    auth_header_name: str | None = None,
) -> dict[str, Any]:
    """Check skill health by performing HEAD request to SKILL.md URL.

    Args:
        url: URL to SKILL.md file
        auth_scheme: Auth scheme for private repos
        auth_credential_encrypted: Encrypted credential
        auth_header_name: Custom header name

    Returns:
        Dict with ``healthy``, ``status_code``, ``error``, ``response_time_ms``
        and ``conclusive``. ``conclusive`` is False for a failure that may pass
        on its own (rate limit, 5xx, timeout); the caller reports it but should
        not store it, since a caller can provoke one by repeating the check.
    """
    import time

    start_time = time.perf_counter()

    # SSRF protection
    if not _is_safe_url(url):
        return {
            "healthy": False,
            "status_code": None,
            "error": "URL failed SSRF validation",
            "response_time_ms": 0,
            "conclusive": True,
        }

    # Build auth headers for private repos
    credential = None
    if auth_scheme not in ("none", "global_credentials") and auth_credential_encrypted:
        from ..utils.credential_encryption import decrypt_credential

        credential = decrypt_credential(auth_credential_encrypted)

    fetch_url, fetch_headers = _build_fetch_headers(url, auth_scheme, credential, auth_header_name)

    try:
        async with _skill_fetch_client() as client:
            github_headers = await _github_auth.get_auth_headers(
                str(url),
                allow_global_credentials=(auth_scheme == "global_credentials"),
            )
            merged_headers = {**github_headers, **fetch_headers}
            status_code, unsafe_hop = await _probe_skill_md(client, fetch_url, merged_headers)

            # SSRF protection: every hop of a real redirect chain was validated
            if unsafe_hop is not None:
                logger.warning(
                    f"SSRF protection: Blocked redirect from {redact_url(url)} to unsafe URL {redact_url(unsafe_hop)}"
                )
                response_time_ms = (time.perf_counter() - start_time) * 1000
                return {
                    "healthy": False,
                    "status_code": None,
                    "error": f"Redirect to unsafe URL blocked: {unsafe_hop}",
                    "response_time_ms": round(response_time_ms, 2),
                    "conclusive": True,
                }

            response_time_ms = (time.perf_counter() - start_time) * 1000

            return {
                "healthy": status_code < 400,
                "status_code": status_code,
                "error": None if status_code < 400 else f"HTTP {status_code}",
                "response_time_ms": round(response_time_ms, 2),
                "conclusive": status_code < 400 or status_code in SKILL_MD_GONE_STATUSES,
            }

    except UrlValidationError as e:
        logger.warning(
            "Skill health check blocked by SSRF guard for URL %s: %s", redact_url(url), e
        )
        response_time_ms = (time.perf_counter() - start_time) * 1000
        return {
            "healthy": False,
            "status_code": None,
            "error": "URL failed SSRF validation",
            "response_time_ms": round(response_time_ms, 2),
            "conclusive": True,
        }
    except httpx.RequestError as e:
        # Log detailed exception on the server, but return a generic message to the client
        logger.error("Error while checking skill health for URL %s: %s", redact_url(url), e)
        response_time_ms = (time.perf_counter() - start_time) * 1000
        return {
            "healthy": False,
            "status_code": None,
            "error": "Unexpected error during health check",
            "response_time_ms": round(response_time_ms, 2),
            "conclusive": False,
        }


async def _fetch_bytes_for_hash(
    client: httpx.AsyncClient,
    url: str,
    rel_path: str,
    auth_scheme: str,
    auth_credential: str | None,
    auth_header_name: str | None,
) -> bytes | None:
    """Fetch one skill file through the SSRF guard for hashing.

    The body is read in chunks and refused once it passes
    SKILL_FETCH_MAX_FILE_BYTES, so a large file cannot exhaust memory.

    Returns:
        The exact response bytes, or None when the URL is unsafe, a redirect
        hop is unsafe, or the fetch fails.

    Raises:
        SkillValidationError: The file is larger than SKILL_FETCH_MAX_FILE_BYTES.
    """
    if not _is_safe_url(url):
        return None
    fetch_url, fetch_headers = _build_fetch_headers(
        url,
        auth_scheme,
        auth_credential,
        auth_header_name,
    )
    try:
        if auth_scheme == "global_credentials":
            fetch_headers = await _github_auth.get_auth_headers(
                fetch_url, allow_global_credentials=True
            )
        async with client.stream(
            "GET",
            fetch_url,
            headers=fetch_headers,
            follow_redirects=True,
            timeout=URL_VALIDATION_TIMEOUT,
        ) as resp:
            unsafe_hop = _unsafe_redirect_target(resp)
            if unsafe_hop is not None:
                logger.warning(
                    "Integrity fetch blocked unsafe redirect to %s", redact_url(unsafe_hop)
                )
                return None
            if resp.status_code >= 400:
                logger.warning("Integrity fetch failed for %s: HTTP %s", rel_path, resp.status_code)
                return None
            return await _read_capped_body(resp, rel_path)
    except UrlValidationError as e:
        logger.warning("Integrity fetch blocked by SSRF guard for %s: %s", rel_path, e)
        return None
    except httpx.RequestError as e:
        logger.warning("Integrity fetch error for %s: %s", rel_path, e)
        return None


async def _read_capped_body(
    response: httpx.Response,
    rel_path: str,
) -> bytes:
    """Read a streamed response body, refusing one larger than the per-file cap."""
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > SKILL_FETCH_MAX_FILE_BYTES:
            raise SkillValidationError(
                f"{rel_path} is larger than {SKILL_FETCH_MAX_FILE_BYTES // (1024 * 1024)} MiB"
            )
    return bytes(body)


def _file_hash(
    rel_path: str,
    content: bytes,
) -> FileHash:
    """Build the baseline entry for one file's exact bytes."""
    return FileHash(
        path=rel_path,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
    )


def _composite_hash(
    file_hashes: list[FileHash],
) -> str:
    """SHA-256 of the sorted path:hash pairs, the baseline's single fingerprint."""
    sorted_entries = sorted(file_hashes, key=lambda h: h.path)
    composite_input = "".join(f"{h.path}:{h.sha256}" for h in sorted_entries)
    return hashlib.sha256(composite_input.encode()).hexdigest()


def _manifest_paths(
    resource_manifest: "SkillResourceManifest | None",
) -> list[str]:
    """Every companion file path in a manifest, across all four buckets."""
    if not resource_manifest:
        return []
    all_resources = (
        resource_manifest.references
        + resource_manifest.scripts
        + resource_manifest.agents
        + resource_manifest.assets
    )
    return [res.path for res in all_resources]


async def _hash_resource_files(
    client: httpx.AsyncClient,
    skill_md_url: str,
    paths: list[str],
    auth_scheme: str,
    auth_credential: str | None,
    auth_header_name: str | None,
    collected_files: dict[str, bytes] | None = None,
) -> tuple[list[FileHash], list[str]]:
    """Hash companion files one at a time.

    When ``collected_files`` is given, each fetched file's exact bytes are
    stored in it under the file's relative path, for the security scan.

    Returns:
        (hashes for files that were fetched, paths that could not be fetched)
    """
    from ..utils.url_utils import derive_resource_url

    hashed: list[FileHash] = []
    failed: list[str] = []
    for rel_path in paths:
        res_url = derive_resource_url(skill_md_url, rel_path)
        content = await _fetch_bytes_for_hash(
            client, res_url, rel_path, auth_scheme, auth_credential, auth_header_name
        )
        if content is None:
            failed.append(rel_path)
            continue
        hashed.append(_file_hash(rel_path, content))
        if collected_files is not None:
            collected_files[rel_path] = content
    return hashed, failed


async def _compute_content_integrity(
    skill_md_url: str,
    resource_manifest: "SkillResourceManifest | None",
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
    skill_md_check: Callable[[bytes], None] | None = None,
    collected_files: dict[str, bytes] | None = None,
) -> ContentIntegrity | None:
    """Compute SHA-256 hashes for SKILL.md and all companion resources.

    ``skill_md_check``, when given, is called with the SKILL.md bytes before
    anything is hashed, so it validates the same bytes the baseline records.
    Whatever it raises propagates.

    ``collected_files``, when given, receives the exact bytes of every file
    that was hashed, keyed by relative path, so the security scan checks the
    same bytes the baseline records. The file count and total size are capped
    by SKILL_FETCH_MAX_FILES and SKILL_FETCH_MAX_TOTAL_BYTES.

    Raises:
        SkillValidationError: The skill has too many files or too many bytes,
            or a single file is too large, or ``skill_md_check`` refused it.

    Also parses the SKILL.md frontmatter from the same bytes it hashes, for
    the MCP Skills extension.

    Returns a ContentIntegrity record with per-file hashes and a composite
    hash, or None if the SKILL.md cannot be fetched.
    """
    resource_paths = _manifest_paths(resource_manifest)
    if len(resource_paths) + 1 > SKILL_FETCH_MAX_FILES:
        raise SkillValidationError(
            f"The skill has {len(resource_paths) + 1} files; the limit is {SKILL_FETCH_MAX_FILES}"
        )
    async with _skill_fetch_client() as client:
        skill_md_bytes = await _fetch_bytes_for_hash(
            client, skill_md_url, "SKILL.md", auth_scheme, auth_credential, auth_header_name
        )
        if skill_md_bytes is None:
            return None
        if collected_files is not None:
            collected_files["SKILL.md"] = skill_md_bytes
        if skill_md_check is not None:
            try:
                skill_md_check(skill_md_bytes)
            except SkillValidationError:
                raise
            except Exception as e:
                logger.exception("SKILL.md frontmatter check failed unexpectedly")
                if settings.skill_frontmatter_validation_enabled:
                    raise SkillValidationError(
                        "SKILL.md frontmatter could not be checked; see the registry log"
                    ) from e
        resource_hashes, _failed = await _hash_resource_files(
            client,
            skill_md_url,
            resource_paths,
            auth_scheme,
            auth_credential,
            auth_header_name,
            collected_files=collected_files,
        )

    file_hashes = [_file_hash("SKILL.md", skill_md_bytes)] + resource_hashes
    total_bytes = sum(fh.size_bytes for fh in file_hashes)
    if total_bytes > SKILL_FETCH_MAX_TOTAL_BYTES:
        raise SkillValidationError(
            f"The skill's files add up to {total_bytes} bytes; the limit is "
            f"{SKILL_FETCH_MAX_TOTAL_BYTES}"
        )
    parsed = await asyncio.to_thread(parse_frontmatter_for_mcp, skill_md_bytes)
    return ContentIntegrity(
        composite_hash=_composite_hash(file_hashes),
        file_hashes=file_hashes,
        computed_at=datetime.now(UTC),
        skill_md_frontmatter=parsed.frontmatter,
        skill_md_frontmatter_problem=_problem_text(parsed.problem, parsed.detail),
    )


def _validate_skill_md_frontmatter(
    skill_md: bytes,
    raw_url: str,
    registry_name: str,
) -> str | None:
    """Check the SKILL.md frontmatter strictly and return the version it declares.

    The frontmatter ``name`` must equal the name of the folder that holds
    SKILL.md, and ``description`` must not be empty. A SKILL.md at the root of
    its repository has no folder, so only the description is checked there.

    Args:
        skill_md: The exact SKILL.md bytes fetched from ``raw_url``.
        raw_url: The URL the bytes came from.

    Returns:
        The frontmatter ``version`` (or ``metadata.version``), else None.

    Raises:
        SkillValidationError: If the frontmatter is missing, unreadable, names
            a different folder or has no description, or declares a version
            longer than ``MAX_SKILL_VERSION_CHARS``.
    """
    try:
        text = skill_md.decode("utf-8")
    except UnicodeDecodeError as e:
        raise SkillValidationError("SKILL.md is not valid UTF-8 text") from e

    frontmatter = read_registration_frontmatter(text)
    if not frontmatter.has_block:
        raise SkillValidationError(
            "SKILL.md must start with a '---' frontmatter block that sets name and description"
        )
    if not frontmatter.parsed:
        raise SkillValidationError("SKILL.md frontmatter is not valid plain YAML")

    problems: list[str] = []
    folder = skill_md_folder_name(raw_url)
    if frontmatter.name is None:
        problems.append("frontmatter 'name' is missing")
    elif folder is None:
        logger.info(
            "SKILL.md is at the repository root, so its name is not checked against a folder"
        )
    elif frontmatter.name != folder:
        problems.append(
            f"frontmatter name '{frontmatter.name[:MAX_REPORTED_NAME_CHARS]}' "
            f"must match the folder that holds SKILL.md ('{folder[:MAX_REPORTED_NAME_CHARS]}')"
        )
    if frontmatter.description is None:
        problems.append("frontmatter 'description' is missing or empty")
    version_problem = _version_problem(frontmatter.version)
    if version_problem:
        problems.append(version_problem)
    serve_problem = frontmatter_serve_problem(skill_md, registry_name)
    if serve_problem:
        problems.append(f"the MCP Skills extension could not list it: {serve_problem}")
    if problems:
        raise SkillValidationError("Invalid SKILL.md: " + "; ".join(problems))
    return frontmatter.version


def _version_problem(
    version: str | None,
) -> str | None:
    """Say why a frontmatter version cannot be stored, else None."""
    if not version:
        return None
    if len(version) > MAX_SKILL_VERSION_CHARS:
        return f"frontmatter version is longer than {MAX_SKILL_VERSION_CHARS} characters"
    if any(ord(char) < 32 or ord(char) == 127 for char in version):
        return "frontmatter version contains control characters"
    return None


def _declared_frontmatter_version(
    skill_md: bytes,
) -> str | None:
    """Read the frontmatter version without validating anything else.

    Args:
        skill_md: The exact SKILL.md bytes.

    Returns:
        The version, or None when there is none, the file is unreadable, or
        the version is longer than ``MAX_SKILL_VERSION_CHARS``.
    """
    try:
        version = read_registration_frontmatter(skill_md.decode("utf-8")).version
    except UnicodeDecodeError:
        return None
    problem = _version_problem(version)
    if problem:
        logger.warning("Ignoring the SKILL.md frontmatter version: %s", problem)
        return None
    return version


def _check_skill_md_frontmatter(
    skill_md: bytes,
    raw_url: str,
    registry_name: str,
) -> str | None:
    """Return the version the SKILL.md declares, validating it when the setting is on.

    With ``SKILL_FRONTMATTER_VALIDATION_ENABLED`` off, nothing is rejected and
    only the version is read. With it on, see ``_validate_skill_md_frontmatter``.

    Args:
        skill_md: The exact SKILL.md bytes fetched from ``raw_url``.
        raw_url: The URL the bytes came from.
        registry_name: The name the skill is registered under.

    Returns:
        The frontmatter version, else None.

    Raises:
        SkillValidationError: Only with the setting on, when the frontmatter fails validation.
    """
    if settings.skill_frontmatter_validation_enabled:
        return _validate_skill_md_frontmatter(skill_md, raw_url, registry_name)
    return _declared_frontmatter_version(skill_md)


def _request_version(
    request: SkillRegistrationRequest,
) -> str | None:
    """The version the registration request carries, from ``version`` or ``metadata``."""
    if request.version:
        return request.version
    if request.metadata:
        return request.metadata.get("version")
    return None


def _listed_registry_tools(
    integrity: ContentIntegrity | None,
) -> list[ToolReference]:
    """Return the MCP server tools that the SKILL.md lists in allowed-tools.

    They are written "server/tool" or "mcp__server__tool". Names without a
    server, such as "Read" or "Bash(git:*)", are the assistant's own tools.
    Only the first ``MAX_SKILL_TOOLS`` are kept.
    """
    listed = ((integrity and integrity.skill_md_frontmatter) or {}).get("allowed-tools")
    entries = listed if isinstance(listed, list) else [listed]
    text = " ".join(entry for entry in entries if isinstance(entry, str))
    tools = {}
    for name in re.sub(r"\([^)]*\)", "", text).replace(",", " ").split():
        if name.startswith("mcp__"):
            server, _, tool = name.removeprefix("mcp__").partition("__")
        else:
            server, _, tool = name.rpartition("/")
        if server.strip("/") and tool and tool != "*":
            path = f"/{server.strip('/')}"
            tools[path, tool] = ToolReference(tool_name=tool, server_path=path)
    if len(tools) > MAX_SKILL_TOOLS:
        logger.warning(
            "SKILL.md lists %d MCP server tools; keeping the first %d", len(tools), MAX_SKILL_TOOLS
        )
    return list(tools.values())[:MAX_SKILL_TOOLS]


def _apply_frontmatter_version(
    request: SkillRegistrationRequest,
    frontmatter_version: str | None,
) -> SkillRegistrationRequest:
    """Fill the request's ``version`` from the SKILL.md frontmatter when it has none.

    The request wins when it carries a version. A differing frontmatter value
    is logged and not applied.

    Args:
        request: The registration request.
        frontmatter_version: The version the SKILL.md declares, if any.

    Returns:
        ``request``, or a copy with ``version`` set.
    """
    if not frontmatter_version:
        return request
    request_version = _request_version(request)
    if request_version:
        if request_version != frontmatter_version:
            logger.warning(
                "Skill %s: request version '%s' differs from SKILL.md frontmatter version "
                "'%s'; using the request value",
                request.name,
                request_version,
                frontmatter_version,
            )
        return request
    return request.model_copy(update={"version": frontmatter_version})


def _initial_scan_status() -> str:
    """Return the scan state a freshly fetched baseline starts in.

    Content waits for its scan (pending) when skill scanning runs on
    registration; with scanning off it is served straight away (not_scanned).
    """
    from .skill_scanner import skill_scanner_service

    config = skill_scanner_service.get_scan_config()
    if config.enabled and config.scan_on_registration:
        return SCAN_STATUS_PENDING
    return SCAN_STATUS_NOT_SCANNED


def _hold_for_scan(
    integrity: ContentIntegrity,
) -> ContentIntegrity:
    """Return the baseline with its scan state set for freshly fetched content."""
    return integrity.model_copy(
        update={"scan_status": _initial_scan_status(), "scan_started_at": datetime.now(UTC)}
    )


def _scan_in_progress(
    integrity: ContentIntegrity | None,
) -> bool:
    """True when this baseline's scan started recently and has not finished."""
    if integrity is None or integrity.scan_status != SCAN_STATUS_PENDING:
        return False
    started = integrity.scan_started_at
    if started is None:
        return False
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return datetime.now(UTC) - started < timedelta(seconds=SKILL_SCAN_STALE_SECONDS)


def _should_refresh_content(
    existing: SkillCard,
    updates: dict[str, Any],
    accept_new_content: bool,
) -> bool:
    """Decide whether an update fetches the skill's content again.

    A changed SKILL.md URL always refetches. At an unchanged URL the update
    refetches only when the caller asked for it with accept_new_content.

    Raises:
        SkillValidationError: accept_new_content was asked for but the operator
            turned it off, or the skill has no source to fetch.
        SkillRefreshInProgressError: an earlier refresh is still being scanned.
    """
    if "skill_md_url" in updates:
        _, raw_url = translate_skill_url(str(updates["skill_md_url"]))
        old_raw_url = (
            existing.skill_md_raw_url or translate_skill_url(str(existing.skill_md_url))[1]
        )
        if raw_url != str(old_raw_url):
            return True
    if not accept_new_content:
        return False
    if not settings.skill_update_refetch_enabled:
        raise SkillValidationError(
            "Accepting new content is turned off on this registry "
            "(SKILL_UPDATE_REFETCH_ENABLED=false)"
        )
    if existing.skill_md_content:
        raise SkillValidationError(
            "This skill's SKILL.md is stored in the registry; there is no source to fetch"
        )
    if _scan_in_progress(existing.content_integrity):
        raise SkillRefreshInProgressError(existing.path)
    return True


def _tags_without_drift(
    existing: SkillCard,
    updates: dict[str, Any],
) -> list[str]:
    """Return the tags to save after a refresh, without the drift tag.

    Starts from the request's tags when it sent any, because a PUT from the UI
    echoes the tags it displayed, which can include the drift tag.
    """
    base = updates["tags"] if "tags" in updates else (existing.tags or [])
    return [tag for tag in base if tag != CONTENT_DRIFTED_TAG]


async def _refresh_skill_content(
    existing: SkillCard,
    updates: dict[str, Any],
    fetched_files: dict[str, bytes] | None = None,
) -> None:
    """Validate replacement content and refresh its derived state before saving.

    The new baseline starts with drift cleared and its scan state set
    (pending, or not_scanned when scanning is off). ``fetched_files``, when
    given, receives the exact bytes that were fingerprinted.
    """
    merged = existing.model_copy(update=updates)
    _, raw_url = translate_skill_url(str(merged.skill_md_url))
    if not _is_safe_url(raw_url):
        raise SkillUrlValidationError(raw_url, "URL failed validation")
    auth_scheme, credential, header_name = _decrypt_skill_auth(merged)
    try:
        manifest = await _discover_skill_resources(raw_url, auth_scheme, credential, header_name)
    except Exception as e:
        logger.warning("Resource discovery error for %s: %s", redact_url(raw_url), type(e).__name__)
        manifest = None
    declared_versions: list[str | None] = []
    integrity = await _compute_content_integrity(
        raw_url,
        manifest,
        auth_scheme,
        credential,
        header_name,
        skill_md_check=lambda skill_md: declared_versions.append(
            _check_skill_md_frontmatter(skill_md, raw_url, merged.name)
        ),
        collected_files=fetched_files,
    )
    if integrity is None:
        raise SkillUrlValidationError(
            raw_url, "Could not fetch the skill's SKILL.md to refresh its content"
        )
    integrity = _hold_for_scan(integrity)
    skill_md_hash = next((fh.sha256 for fh in integrity.file_hashes if fh.path == "SKILL.md"), None)
    if not skill_md_hash:
        raise SkillUrlValidationError(raw_url, "Could not compute replacement content integrity")

    updates.update(
        skill_md_raw_url=raw_url,
        skill_md_content=None,
        resource_manifest=manifest.model_dump(mode="json") if manifest else None,
        content_integrity=integrity.model_dump(mode="json"),
        content_version=skill_md_hash[:16],
        content_updated_at=integrity.computed_at.isoformat(),
        tags=_tags_without_drift(existing, updates),
    )
    # Tools set by hand stay. None, or those read from the old SKILL.md, follow the new one.
    # Tools sent with this update are dicts here, so they never equal a ToolReference and
    # always win. Keep it that way: they are the caller's choice.
    if merged.allowed_tools in ([], _listed_registry_tools(existing.content_integrity)):
        updates["allowed_tools"] = [t.model_dump() for t in _listed_registry_tools(integrity)]
    logger.info(
        "Refreshed content of %s: %d file(s), scan state %s",
        existing.path,
        len(integrity.file_hashes),
        integrity.scan_status,
    )
    _fill_update_version(existing, updates, declared_versions[0] if declared_versions else None)


def _fill_update_version(
    existing: SkillCard,
    updates: dict[str, Any],
    frontmatter_version: str | None,
) -> None:
    """Set ``metadata.version`` for an update that replaces SKILL.md.

    The update's own version wins, whether it arrives as ``version`` or as
    ``metadata.version``. Otherwise the stored version stays, and the new
    SKILL.md's frontmatter version is used only when the skill has none.

    Args:
        existing: The skill before the update.
        updates: The update payload, changed in place.
        frontmatter_version: The version the replacement SKILL.md declares.
    """
    metadata = updates.get("metadata")
    if metadata is None:
        metadata = existing.metadata.model_dump(mode="json") if existing.metadata else {}
    # The PUT route stores only ``metadata.version``, so carry a top-level one there.
    requested = updates.get("version") or metadata.get("version")
    if requested:
        if requested != metadata.get("version"):
            updates["metadata"] = {**metadata, "version": requested}
        return
    if frontmatter_version:
        updates["metadata"] = {**metadata, "version": frontmatter_version}


def _decrypt_skill_auth(
    skill: SkillCard,
) -> tuple[str, str | None, str | None]:
    """Extract and decrypt authentication details from a skill.

    Returns (auth_scheme, plaintext_credential_or_none, auth_header_name).
    """
    auth_scheme = getattr(skill, "auth_scheme", "none")
    encrypted_cred = getattr(skill, "auth_credential_encrypted", None)
    credential = None
    if auth_scheme not in ("none", "global_credentials") and encrypted_cred:
        from ..utils.credential_encryption import decrypt_credential

        credential = decrypt_credential(encrypted_cred)
    return auth_scheme, credential, getattr(skill, "auth_header_name", None)


async def _build_skill_fetch_request(
    url: str,
    skill: SkillCard,
) -> tuple[str, dict[str, str]]:
    """Build the fetch URL and auth headers for a request made for a skill.

    ``global_credentials`` skills get the shared GitHub headers; every other
    scheme uses only the skill's own credential.

    Returns (fetch_url, headers) tuple.
    """
    auth_scheme, credential, auth_header_name = _decrypt_skill_auth(skill)
    fetch_url, fetch_headers = _build_fetch_headers(
        url,
        auth_scheme,
        credential,
        auth_header_name,
    )

    if auth_scheme == "global_credentials":
        github_headers = await _github_auth.get_auth_headers(
            fetch_url, allow_global_credentials=True
        )
        return fetch_url, github_headers

    # none / bearer / api_key: use only the caller-supplied credential.
    return fetch_url, fetch_headers


async def _fetch_authenticated_content(
    url: str,
    skill: SkillCard,
    *,
    max_size: int | None = None,
    timeout: float = 30.0,
) -> "httpx.Response":
    """Fetch content from a URL using the skill's encrypted credentials.

    Handles SSRF validation, credential decryption, header building,
    and redirect safety checks.

    Raises:
        SkillContentSSRFError: URL or redirect target fails SSRF check.
        SkillContentFetchError: Upstream returned an HTTP error or was unreachable.
        SkillContentTooLargeError: Response body exceeds max_size.
    """
    from ..exceptions import (
        SkillContentFetchError,
        SkillContentSSRFError,
        SkillContentTooLargeError,
    )

    if not _is_safe_url(url):
        raise SkillContentSSRFError(url)

    fetch_url, merged_headers = await _build_skill_fetch_request(url, skill)

    try:
        async with _skill_fetch_client() as client:
            response = await client.get(
                fetch_url,
                headers=merged_headers,
                follow_redirects=True,
                timeout=timeout,
            )

            unsafe_hop = _unsafe_redirect_target(response)
            if unsafe_hop is not None:
                raise SkillContentSSRFError(unsafe_hop)

            if response.status_code >= 400:
                raise SkillContentFetchError(
                    url,
                    f"HTTP {response.status_code}",
                    upstream_status=response.status_code,
                )

            if max_size and len(response.content) > max_size:
                raise SkillContentTooLargeError(max_size)

            return response
    except UrlValidationError as e:
        logger.warning("Skill content fetch blocked by SSRF guard for %s: %s", redact_url(url), e)
        raise SkillContentSSRFError(url) from e
    except httpx.RequestError as e:
        logger.error("Failed to fetch from %s: %s", redact_url(url), e)
        raise SkillContentFetchError(url, str(e))


async def verify_served_bytes(
    service: "SkillService",
    skill: SkillCard,
    file_path: str,
    content_bytes: bytes,
) -> None:
    """Refuse fetched bytes that do not match the skill's approved baseline.

    Runs before the content route returns anything, so a reader never gets
    bytes the registry has not fingerprinted (and, through the scan state,
    scanned). On a mismatch the drift is recorded against the baseline the
    caller read, the skill is disabled, and SkillContentDriftError is raised.
    A file with no fingerprint in the baseline is refused without recording
    drift. A skill with no baseline at all, recorded before baselines existed,
    is let through with a warning.

    Raises:
        SkillContentDriftError: The bytes differ from the baseline, or the file
            has no fingerprint in it.
    """
    integrity = skill.content_integrity
    if integrity is None or not integrity.file_hashes:
        logger.warning(
            "Serving %s of %s without a content baseline; register it again or run the "
            "baseline backfill",
            file_path,
            skill.path,
        )
        return

    expected = {fh.path: fh.sha256 for fh in integrity.file_hashes}.get(file_path)
    if expected is None:
        raise SkillContentDriftError(
            skill.path,
            file_path,
            "has no fingerprint in the skill's baseline; refresh the skill's resources "
            "or update it with accept_new_content",
        )

    if hashlib.sha256(content_bytes).hexdigest() == expected:
        return

    await service.record_drift(skill.path, integrity.composite_hash, file_path)
    raise SkillContentDriftError(
        skill.path,
        file_path,
        "changed since the skill's content was approved; the skill has been disabled. "
        "Update it with accept_new_content to accept the new content",
    )


def _build_skill_card(
    request: SkillRegistrationRequest,
    path: str,
    owner: str | None,
    content_version: str | None,
    content_updated_at: datetime | None,
    skill_md_raw_url: str | None = None,
    resource_manifest: "SkillResourceManifest | None" = None,
    content_integrity: ContentIntegrity | None = None,
    owner_id: str | None = None,
    owner_provider: str | None = None,
) -> SkillCard:
    """Build SkillCard from registration request.

    Args:
        request: Registration request
        path: Skill path
        owner: Owner username/email
        owner_id: Owner's identity-provider account id, or None
        owner_provider: Login provider that issued owner_id, display only
        content_version: Content hash
        content_updated_at: Content update timestamp
        skill_md_raw_url: Raw URL for fetching SKILL.md content
        resource_manifest: Discovered companion resource files

    Returns:
        SkillCard instance
    """
    # Convert metadata dict to SkillMetadata if provided
    # Use explicit version field if provided, otherwise fall back to metadata.version
    version = request.version
    if not version and request.metadata:
        version = request.metadata.get("version")

    metadata = None
    if request.metadata or version:
        metadata = SkillMetadata(
            author=request.metadata.get("author") if request.metadata else None,
            version=version,
            extra={k: v for k, v in request.metadata.items() if k not in ("author", "version")}
            if request.metadata
            else {},
        )

    # Encrypt credential if provided
    auth_credential_encrypted = None
    credential_updated_at = None
    if getattr(request, "auth_credential", None) and getattr(
        request, "auth_scheme", "none"
    ) not in ("none", "global_credentials"):
        from ..utils.credential_encryption import encrypt_credential

        auth_credential_encrypted = encrypt_credential(request.auth_credential)
        credential_updated_at = datetime.now(UTC)

    # Encrypt static upstream auth headers (the proxy-hop credential, distinct
    # from auth_credential above which is for the SKILL.md fetch). Reuses the
    # shared server-dict encryptor: {name, value} -> {name, value_encrypted}.
    custom_headers_encrypted = None
    custom_header_names: list[str] = []
    custom_header_overridable_names: list[str] = []
    custom_headers_updated_at = None
    if getattr(request, "custom_headers", None):
        from ..utils.credential_encryption import (
            encrypt_custom_headers_in_server_dict,
            validate_custom_headers,
        )

        # Same header policy as the MCP-server route (reserved-name block + count
        # cap, + the per-header overridable rules): a skill must not register a
        # gateway-managed header for injection.
        validate_custom_headers(request.custom_headers)
        _ch: dict[str, Any] = {"custom_headers": request.custom_headers}
        encrypt_custom_headers_in_server_dict(_ch)
        custom_headers_encrypted = _ch.get("custom_headers_encrypted")
        custom_header_names = _ch.get("custom_header_names", [])
        custom_header_overridable_names = _ch.get("custom_header_overridable_names", [])
        custom_headers_updated_at = _ch.get("custom_headers_updated_at")

    return SkillCard(
        path=path,
        id=resolve_asset_id(request.id),
        name=request.name,
        description=request.description,
        skill_md_url=request.skill_md_url,
        skill_md_raw_url=skill_md_raw_url,
        repository_url=request.repository_url,
        license=request.license,
        compatibility=request.compatibility,
        requirements=request.requirements,
        target_agents=request.target_agents,
        metadata=metadata,
        allowed_tools=request.allowed_tools,
        tags=request.tags,
        visibility=request.visibility,
        allowed_groups=request.allowed_groups,
        owner=owner,
        owner_id=owner_id,
        owner_provider=owner_provider,
        is_enabled=True,
        status=request.status,
        auth_scheme=getattr(request, "auth_scheme", "none"),
        auth_credential_encrypted=auth_credential_encrypted,
        auth_header_name=getattr(request, "auth_header_name", None),
        credential_updated_at=credential_updated_at,
        resource_manifest=resource_manifest,
        content_version=content_version,
        content_updated_at=content_updated_at,
        content_integrity=content_integrity,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        # Gateway-proxy opt-in (validated on the request model; carried through).
        is_proxied=request.is_proxied,
        proxy_target_url=request.proxy_target_url,
        proxy_streaming=getattr(request, "proxy_streaming", False),
        # Static upstream auth headers for the proxy hop (encrypted above).
        custom_headers_encrypted=custom_headers_encrypted,
        custom_header_names=custom_header_names,
        custom_header_overridable_names=custom_header_overridable_names,
        custom_headers_updated_at=custom_headers_updated_at,
    )


class SkillService:
    """Service for skill CRUD operations.

    Simplified design with no in-memory state duplication.
    Database is the source of truth.
    """

    def __init__(self):
        self._repo: SkillRepositoryBase | None = None
        self._search_repo: SearchRepositoryBase | None = None

    def _get_repo(self) -> SkillRepositoryBase:
        """Lazy initialization of repository."""
        if self._repo is None:
            self._repo = get_skill_repository()
        return self._repo

    def _get_search_repo(self) -> SearchRepositoryBase:
        """Lazy initialization of search repository."""
        if self._search_repo is None:
            self._search_repo = get_search_repository()
        return self._search_repo

    async def _validate_and_pin_skill_proxy(
        self,
        skill: SkillCard,
    ) -> None:
        """Resolve+validate the skill's proxy target and pin the resolved IPs.

        No-op when the skill is not proxied / has no resolvable target. Raises
        (ValueError / EgressPolicyError, surfaced as a 4xx by the route) when the
        target resolves to a denied IP, so a bad target is rejected at
        registration rather than silently dropped at render. On success the
        resolved IPs + host are written back onto the skill for pin bookkeeping.
        """
        if not skill.is_proxied:
            return
        pin = await validate_and_pin_proxy_target(
            "skill",
            {
                "is_proxied": skill.is_proxied,
                "proxy_target_url": skill.proxy_target_url,
                "proxy_disabled_reason": skill.proxy_disabled_reason,
            },
        )
        if pin:
            skill.proxy_resolved_ips = pin["proxy_resolved_ips"]
            skill.proxy_target_host = pin["proxy_target_host"]

    async def register_skill(
        self,
        request: SkillRegistrationRequest,
        owner: str | None = None,
        validate_url: bool = True,
        fetched_files: dict[str, bytes] | None = None,
        owner_id: str | None = None,
        owner_provider: str | None = None,
    ) -> SkillCard:
        """Register a new skill.

        Args:
            request: Skill registration request
            owner: Owner username/email for access control
            owner_id: Owner's identity-provider account id, or None
            owner_provider: Login provider that issued owner_id, display only
            validate_url: Whether to validate SKILL.md URL
            fetched_files: When given, receives the exact bytes of every file
                that was fingerprinted, for the security scan. The new
                baseline is then held (scan_status pending) until that scan
                records its result.

        Returns:
            Created SkillCard

        Raises:
            SkillUrlValidationError: If URL validation fails
            SkillValidationError: If the SKILL.md frontmatter fails validation
            SkillAlreadyExistsError: If skill name exists
        """
        # Generate path
        path = normalize_skill_path(request.name)

        # Translate URL to get the raw URL for content fetching
        _, raw_url = translate_skill_url(str(request.skill_md_url))

        # Validate URL and get content hash (validate the raw URL)
        content_version = None
        content_updated_at = None

        if validate_url:
            validation = await _validate_skill_md_url(
                raw_url,
                auth_scheme=getattr(request, "auth_scheme", "none"),
                auth_credential=getattr(request, "auth_credential", None),
                auth_header_name=getattr(request, "auth_header_name", None),
            )
            content_version = validation["content_version"]
            content_updated_at = validation["content_updated_at"]

        # Discover companion resource files (non-fatal)
        resource_manifest = None
        try:
            resource_manifest = await _discover_skill_resources(
                raw_url,
                auth_scheme=getattr(request, "auth_scheme", "none"),
                auth_credential=getattr(request, "auth_credential", None),
                auth_header_name=getattr(request, "auth_header_name", None),
            )
        except Exception as e:
            logger.warning("Resource discovery failed for %s: %s", request.name, e)

        # Compute content integrity (SKILL.md + all resources)
        # The frontmatter check runs on these same bytes, so what is validated is
        # what the baseline (and the MCP listing) records.
        content_integrity = None
        declared_versions: list[str | None] = []
        skill_md_check = None
        if validate_url:

            def skill_md_check(skill_md: bytes) -> None:
                declared_versions.append(
                    _check_skill_md_frontmatter(skill_md, raw_url, request.name)
                )

        try:
            content_integrity = await _compute_content_integrity(
                raw_url,
                resource_manifest,
                auth_scheme=getattr(request, "auth_scheme", "none"),
                auth_credential=getattr(request, "auth_credential", None),
                auth_header_name=getattr(request, "auth_header_name", None),
                skill_md_check=skill_md_check,
                collected_files=fetched_files,
            )
        except SkillValidationError:
            raise
        except Exception as e:
            logger.warning("Content integrity computation failed for %s: %s", request.name, e)
        if content_integrity is not None and fetched_files is not None:
            content_integrity = _hold_for_scan(content_integrity)
        if validate_url and settings.skill_frontmatter_validation_enabled and not declared_versions:
            raise SkillValidationError(
                "SKILL.md could not be fetched for frontmatter validation; try again"
            )
        if declared_versions:
            request = _apply_frontmatter_version(request, declared_versions[0])
        if not request.allowed_tools:
            tools = _listed_registry_tools(content_integrity)
            request = request.model_copy(update={"allowed_tools": tools})

        # Build SkillCard. _build_skill_card validates custom_headers against the
        # gateway header policy (reserved-name block + count cap) and raises
        # ValueError on violation; surface that as a 400, not a 500.
        try:
            skill = _build_skill_card(
                request=request,
                path=path,
                owner=owner,
                content_version=content_version,
                content_updated_at=content_updated_at,
                skill_md_raw_url=raw_url,
                resource_manifest=resource_manifest,
                content_integrity=content_integrity,
                owner_id=owner_id,
                owner_provider=owner_provider,
            )
        except ValueError as e:
            raise SkillValidationError(str(e)) from e

        # Gateway-proxy SSRF layer 2: when opting into proxying, resolve the target
        # hostname and validate every resolved IP against the egress policy, then
        # pin the resolved IPs. Rejects a metadata/private target at registration
        # (clear error) rather than silently dropping the route at render.
        await self._validate_and_pin_skill_proxy(skill)

        # Save to repository
        repo = self._get_repo()

        # Id uniqueness pre-check (#1276): a caller-supplied id must not
        # collide with an existing skill. Raise -> route maps to 409.
        if skill.id and await repo.find_by_id(skill.id):
            logger.warning(f"Skill registration rejected: id '{skill.id}' already exists")
            ASSET_ID_CONFLICT_TOTAL.labels(asset_type="skill").inc()
            raise AssetIdConflictError(asset_type="skill", asset_id=skill.id)

        created_skill = await repo.create(skill)

        # Index for search
        try:
            search_repo = self._get_search_repo()
            await search_repo.index_skill(
                path=path,
                skill=created_skill,
                is_enabled=True,
            )
        except Exception as e:
            logger.warning(f"Failed to index skill for search: {e}")

        logger.info(f"Registered skill: {path}")
        return created_skill

    async def get_skill(
        self,
        path: str,
    ) -> SkillCard | None:
        """Get a skill by path."""
        normalized = normalize_skill_path(path)
        repo = self._get_repo()
        return await repo.get(normalized)

    async def list_skills(
        self,
        include_disabled: bool = False,
        tag: str | None = None,
        visibility: str | None = None,
        registry_name: str | None = None,
    ) -> list[SkillInfo]:
        """List skills with optional filtering.

        Uses database-level filtering for performance.

        Args:
            include_disabled: Whether to include disabled skills
            tag: Filter by tag
            visibility: Filter by visibility
            registry_name: Filter by registry

        Returns:
            List of SkillInfo summaries
        """
        repo = self._get_repo()
        skills = await repo.list_filtered(
            include_disabled=include_disabled,
            tag=tag,
            visibility=visibility,
            registry_name=registry_name,
        )

        return [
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
                allowed_tools=s.allowed_tools,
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
                # Gateway-proxy opt-in: carry through so listings show the badge
                # and the edit modal populates (proxy_client_url is server-derived).
                is_proxied=s.is_proxied,
                proxy_target_url=s.proxy_target_url,
                proxy_client_url=s.proxy_client_url,
            )
            for s in skills
        ]

    async def list_skills_for_user(
        self,
        user_context: dict[str, Any] | None,
        include_disabled: bool = False,
        tag: str | None = None,
        apply_view_all: bool = True,
    ) -> list[SkillInfo]:
        """List skills filtered by user's visibility access.

        Args:
            user_context: User context with groups and username
            include_disabled: Whether to include disabled skills
            tag: Filter by tag
            apply_view_all: Let read-only admins (view_all) see every skill. The
                MCP manifests list passes False: it leads into a content read,
                and the content endpoint never honors view_all. Admins still
                see every skill either way.

        Returns:
            List of SkillInfo visible to user

        Authorization is two-layered, matching servers/agents/custom entities:
        first the type-level ``list_skills`` discovery gate (a caller with no
        ``list_skills`` grant sees zero skills — including public ones), then the
        per-record visibility check (public/private-owner/group). The discovery
        gate is defense-in-depth ON TOP of visibility, not a replacement.
        """
        all_skills = await self.list_skills(
            include_disabled=include_disabled,
            tag=tag,
        )

        # Admins and holders of the read-only view_all permission (issue #2099)
        # see every skill. This method serves read paths only.
        if apply_view_all and can_skip_read_visibility(user_context):
            return all_skills
        if (user_context or {}).get("is_admin"):
            return all_skills

        # Discovery gate (list_skills). accessible_skills is derived at auth time
        # via the canonical accessible_resources_for("skill", ...): ["all"] or the
        # named skills. Anonymous callers (no context) have no grant -> [] -> see
        # nothing, which is the intended strict parity with list_service.
        accessible_skills = (user_context or {}).get("accessible_skills") or []
        discover_all = "all" in accessible_skills
        if not discover_all and not accessible_skills:
            return []

        user_groups = set((user_context or {}).get("groups", []))

        filtered = []
        for skill in all_skills:
            # Type-level discovery gate first.
            if not discover_all and skill.name not in accessible_skills:
                continue
            # Then per-record visibility (unchanged).
            if skill.visibility == VisibilityEnum.PUBLIC:
                filtered.append(skill)
            elif skill.visibility == VisibilityEnum.PRIVATE:
                # Check owner directly from SkillInfo (no N+1 query)
                if is_owner(skill, user_context, entity_type="skill", action="read"):
                    filtered.append(skill)
            elif skill.visibility == VisibilityEnum.GROUP:
                if user_groups & set(skill.allowed_groups):
                    filtered.append(skill)

        return filtered

    async def list_mcp_manifests_for_user(
        self,
        user_context: dict[str, Any] | None,
    ) -> SkillMcpManifestList:
        """List the caller's skills in the shape the MCP Skills extension needs.

        The candidates are exactly the skills the caller could read through the
        content endpoint: the list_skills discovery grant, then visibility, with
        no view_all widening. Each candidate is listed only when an MCP client
        can verify it (see ``skill_mcp.mcp_skip_reason_key``).

        Two database reads whatever the skill count: the visibility-filtered
        list, then one bulk fetch of the integrity records.

        Raises:
            RuntimeError: The bulk fetch returned nothing for a non-empty
                candidate list, which means the read failed. Raising keeps a
                storage failure from looking like "no skills".
        """
        readable = await self.list_skills_for_user(
            user_context,
            include_disabled=False,
            apply_view_all=False,
        )
        if not readable:
            return SkillMcpManifestList()
        docs = await self._get_repo().list_by_paths(
            [skill.path for skill in readable],
            fields=MCP_MANIFEST_FIELDS,
        )
        if not docs:
            raise RuntimeError(
                f"Could not read integrity records for {len(readable)} skills; "
                "check the skills collection and registry logs"
            )
        manifests: list[SkillMcpManifest] = []
        skipped = 0
        for skill in readable:
            doc = docs.get(skill.path)
            reason_key = mcp_skip_reason_key(doc)
            if reason_key is not None:
                logger.debug(f"MCP manifests: skipping {skill.path}: {reason_key}")
                skipped += 1
                continue
            manifests.append(mcp_manifest_from_doc(doc))
        logger.info(f"MCP manifests: {len(manifests)} listed, {skipped} skipped")
        return SkillMcpManifestList(skills=manifests, skipped_count=skipped)

    async def get_mcp_status(
        self,
        path: str,
        include_detail: bool,
    ) -> SkillMcpStatus:
        """Say whether one skill is served over MCP, and why not.

        The caller has already checked that the user may read the skill.

        Args:
            path: Normalized skill path.
            include_detail: Include file paths, the ambiguous value or names in
                the reason. Pass False for callers who cannot read the content.

        Returns:
            The status. A skill that does not exist reads as not served.
        """
        docs = await self._get_repo().list_by_paths([path], fields=MCP_MANIFEST_FIELDS)
        doc = docs.get(path)
        reason_key = mcp_skip_reason_key(doc)
        if reason_key is None:
            return SkillMcpStatus(path=path, served=True)
        return SkillMcpStatus(
            path=path,
            served=False,
            reason=mcp_skip_reason_text(doc, reason_key, include_detail),
        )

    async def sync_baseline_with_manifest(
        self,
        skill: SkillCard,
    ) -> tuple[list[str], list[str]]:
        """Hash files new to the manifest and drop hashes of removed files.

        Called after refresh-resources stores a new manifest. Existing hashes
        and the drift flag are left alone, so drift detection on existing files
        keeps working. A new file gets the same trust-on-first-use as at
        registration. A skill with no baseline is left for the baseline
        backfill.

        Returns:
            (new files that were hashed, new files that could not be fetched)
        """
        raw_url = skill.skill_md_raw_url or skill.skill_md_url
        if skill.content_integrity is None or not raw_url or skill.skill_md_content:
            return [], []
        doc = {
            "resource_manifest": (
                skill.resource_manifest.model_dump() if skill.resource_manifest else None
            ),
            "content_integrity": skill.content_integrity.model_dump(),
        }
        missing, extra = baseline_gaps(doc)
        if not missing and not extra:
            return [], []
        auth_scheme, auth_credential, auth_header_name = _decrypt_skill_auth(skill)
        async with _skill_fetch_client() as client:
            hashed, failed = await _hash_resource_files(
                client,
                str(raw_url),
                missing,
                auth_scheme,
                auth_credential,
                auth_header_name,
            )
        removed = set(extra)
        kept = [h for h in skill.content_integrity.file_hashes if h.path not in removed]
        file_hashes = kept + hashed
        integrity = skill.content_integrity.model_copy(
            update={"file_hashes": file_hashes, "composite_hash": _composite_hash(file_hashes)}
        )
        if hashed:
            # New files are trusted only once a scan of them passes.
            integrity = _hold_for_scan(integrity)
        await self.update_skill(
            skill.path, {"content_integrity": integrity.model_dump(mode="json")}
        )
        logger.info(
            f"Baseline synced for {skill.path}: {len(hashed)} hashed, "
            f"{len(failed)} unreachable, {len(extra)} removed"
        )
        return [h.path for h in hashed], failed

    async def get_skills_paginated(
        self,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[list[SkillCard], int]:
        """Get a page of skills with total count.

        Used for unrestricted users (admins) where DB-level pagination
        is correct because no skills are filtered out by access control.

        Note: list_paginated and count are separate DB calls, so total_count
        may be slightly inconsistent if skills are added/removed between calls.
        This is standard for offset-based pagination.

        Args:
            skip: Number of skills to skip.
            limit: Maximum number of skills to return.

        Returns:
            Tuple of (page of skills, total count of all skills).
        """
        repo = self._get_repo()
        skills = await repo.list_paginated(skip=skip, limit=limit)
        total = await repo.count()
        return skills, total

    async def update_skill(
        self,
        path: str,
        updates: dict[str, Any],
        *,
        existing: SkillCard | None = None,
        accept_new_content: bool = False,
        fetched_files: dict[str, bytes] | None = None,
    ) -> SkillCard | None:
        """Update a skill.

        The skill's content is fetched again when the SKILL.md URL changes, or
        when ``accept_new_content`` is true (issue #2200). The new baseline is
        then held until its security scan records a result; the caller starts
        that scan with the bytes collected in ``fetched_files``.

        Raises:
            SkillUrlValidationError: The new content could not be fetched.
            SkillValidationError: The content failed a check, or accepting new
                content is not possible for this skill.
            SkillRefreshInProgressError: An earlier refresh is still being scanned.

        Owner fields are removed from ``updates`` in place, so no update can
        change who owns the skill.
        """
        strip_owner_fields(updates)
        normalized = normalize_skill_path(path)
        repo = self._get_repo()

        if "skill_md_url" in updates or accept_new_content:
            existing = existing or await repo.get(normalized)
            if existing is None:
                return None
            if _should_refresh_content(existing, updates, accept_new_content):
                await _refresh_skill_content(existing, updates, fetched_files)

        # Gateway-proxy SSRF layer 2: if this update changes the proxy opt-in or
        # target, resolve+validate the MERGED target (existing values overlaid with
        # the update) and pin the resolved IPs, before persisting. Rejects a
        # metadata/private target at update time. Only reads the DB when a proxy
        # field is actually touched, so non-proxy updates pay no cost.
        if "is_proxied" in updates or "proxy_target_url" in updates:
            existing = await repo.get(normalized)
            if existing is not None:
                merged_is_proxied = updates.get("is_proxied", existing.is_proxied)
                merged_target = updates.get("proxy_target_url", existing.proxy_target_url)
                pin = await validate_and_pin_proxy_target(
                    "skill",
                    {
                        "is_proxied": merged_is_proxied,
                        "proxy_target_url": merged_target,
                        # An update re-enabling proxying must clear a prior auto-disable.
                        "proxy_disabled_reason": None,
                    },
                )
                # Refresh the pin bookkeeping to match the (re)validated target, or
                # clear it when the merged state is no longer a live proxy.
                updates["proxy_resolved_ips"] = pin.get("proxy_resolved_ips", [])
                updates["proxy_target_host"] = pin.get("proxy_target_host")
                updates["proxy_disabled_reason"] = None
                # Credential-misdirection guard: if the effective target changed,
                # the create-time upstream headers were scoped to the OLD host --
                # clear them so we never inject the old host's secret at the new
                # host. (Headers are not settable on update; re-add for the new
                # target via a fresh create.)
                clear_upstream_headers_on_repoint(
                    updates, existing_target=existing.proxy_target_url, new_target=merged_target
                )

        updated = await repo.update(normalized, updates)

        if updated:
            # Update search index
            try:
                search_repo = self._get_search_repo()
                await search_repo.index_skill(
                    path=normalized,
                    skill=updated,
                    is_enabled=updated.is_enabled,
                )
            except Exception as e:
                logger.warning(f"Failed to update skill in search index: {e}")
            logger.info(f"Updated skill: {normalized}")

        return updated

    async def _reindex_skill(
        self,
        path: str,
    ) -> None:
        """Re-index a skill for search after a direct repository write."""
        skill = await self._get_repo().get(path)
        if skill is None:
            return
        try:
            await self._get_search_repo().index_skill(
                path=path, skill=skill, is_enabled=skill.is_enabled
            )
        except Exception as e:
            logger.warning(f"Failed to update skill in search index: {e}")

    async def record_drift(
        self,
        path: str,
        composite_hash: str,
        file_path: str,
    ) -> bool:
        """Record that a served file no longer matches the baseline, and disable the skill.

        The write applies only while the stored baseline still has
        ``composite_hash``, so a read that started before an update cannot
        mark the update's fresh baseline as drifted. Tags come from a fresh
        read, not the caller's copy.

        Returns:
            True when the drift was recorded.
        """
        normalized = normalize_skill_path(path)
        current = await self._get_repo().get(normalized)
        if current is None or current.content_integrity is None:
            return False
        drifted = list(current.content_integrity.drifted_files or [])
        if file_path not in drifted:
            drifted.append(file_path)
        tags = list(current.tags or [])
        if CONTENT_DRIFTED_TAG not in tags:
            tags.append(CONTENT_DRIFTED_TAG)
        updates = {
            "content_integrity.drift_detected": True,
            "content_integrity.drifted_files": drifted,
            "content_integrity.last_drift_check": datetime.now(UTC).isoformat(),
            "tags": tags,
        }
        if not await self._get_repo().update_if_baseline(normalized, composite_hash, updates):
            logger.info("Drift for %s not recorded: its baseline changed", normalized)
            return False
        await self.toggle_skill(normalized, enabled=False)
        logger.warning("Drift detected for %s in skill %s, skill disabled", file_path, normalized)
        return True

    async def record_scan_outcome(
        self,
        path: str,
        composite_hash: str,
        scan_status: str,
        previous_scan: dict | None,
        add_pending_tag: bool,
        disable: bool,
        enable: bool,
    ) -> bool:
        """Record a scan result on the baseline it scanned.

        Nothing changes if the stored baseline is no longer the scanned one:
        a newer baseline has its own scan. Tags are built from a fresh read. A
        passing scan clears ``security-pending`` the way a passing rescan does.

        Returns:
            True when the result was recorded.
        """
        normalized = normalize_skill_path(path)
        current = await self._get_repo().get(normalized)
        integrity = current.content_integrity if current else None
        if integrity is None or integrity.composite_hash != composite_hash:
            logger.info("Scan result for %s discarded: its baseline changed", normalized)
            return False
        tags = list(current.tags or [])
        if scan_status == SCAN_STATUS_PASSED:
            cleared = tags_after_passing_scan(tags, previous_scan)
            if cleared is not None:
                tags = cleared
        elif add_pending_tag and SECURITY_PENDING_TAG not in tags:
            tags.append(SECURITY_PENDING_TAG)
        updates = {"content_integrity.scan_status": scan_status, "tags": tags}
        if not await self._get_repo().update_if_baseline(normalized, composite_hash, updates):
            logger.info("Scan result for %s discarded: its baseline changed", normalized)
            return False
        if disable:
            await self.toggle_skill(normalized, enabled=False)
        elif enable:
            await self.toggle_skill(normalized, enabled=True)
        else:
            await self._reindex_skill(normalized)
        logger.info("Scan state of %s is now %s", normalized, scan_status)
        return True

    async def release_after_review(
        self,
        path: str,
        reviewer: str,
        reason: str,
    ) -> bool:
        """Release a baseline whose scan failed, on an admin's review.

        Applies only to the stored baseline, and only while its scan state is
        failed: new content gets a new baseline and its own scan, so a release
        never covers bytes the admin did not review. Clears security-pending and
        enables the skill.

        Returns:
            True when the baseline was released.

        Raises:
            SkillValidationError: The skill's content has not failed a scan.
        """
        normalized = normalize_skill_path(path)
        current = await self._get_repo().get(normalized)
        integrity = current.content_integrity if current else None
        if integrity is None or integrity.scan_status != SCAN_STATUS_FAILED:
            raise SkillValidationError(
                "Only content that failed its security scan can be released after review"
            )
        tags = [tag for tag in (current.tags or []) if tag != SECURITY_PENDING_TAG]
        updates = {
            "content_integrity.scan_status": SCAN_STATUS_REVIEWED,
            "content_integrity.scan_reviewed_by": reviewer,
            "content_integrity.scan_reviewed_at": datetime.now(UTC).isoformat(),
            "content_integrity.scan_review_reason": reason,
            "tags": tags,
        }
        if not await self._get_repo().update_if_baseline(
            normalized, integrity.composite_hash, updates
        ):
            logger.info("Release of %s not recorded: its baseline changed", normalized)
            return False
        await self.toggle_skill(normalized, enabled=True)
        logger.warning(
            "Skill %s released after a failed scan by %s; reason: %r",
            normalized,
            reviewer,
            reason,
        )
        return True

    async def hold_baseline_for_scan(
        self,
        path: str,
        composite_hash: str,
    ) -> bool:
        """Mark the stored baseline as waiting for a scan, if it is still this one."""
        updates = {
            "content_integrity.scan_status": _initial_scan_status(),
            "content_integrity.scan_started_at": datetime.now(UTC).isoformat(),
        }
        return await self._get_repo().update_if_baseline(
            normalize_skill_path(path), composite_hash, updates
        )

    async def fetch_baseline_files(
        self,
        skill: SkillCard,
    ) -> tuple[dict[str, bytes], str] | None:
        """Fetch every file of the skill's current manifest, for a rescan.

        Returns:
            (files keyed by relative path, composite hash of those bytes), or
            None when SKILL.md could not be fetched.

        Raises:
            SkillValidationError: The files exceed the fetch limits.
        """
        raw_url = skill.skill_md_raw_url or skill.skill_md_url
        if not raw_url or skill.skill_md_content:
            return None
        auth_scheme, credential, header_name = _decrypt_skill_auth(skill)
        files: dict[str, bytes] = {}
        integrity = await _compute_content_integrity(
            str(raw_url),
            skill.resource_manifest,
            auth_scheme,
            credential,
            header_name,
            collected_files=files,
        )
        if integrity is None:
            return None
        return files, integrity.composite_hash

    async def delete_skill(
        self,
        path: str,
    ) -> bool:
        """Delete a skill."""
        from .search_index_cleanup import remove_from_search_index_with_retry

        normalized = normalize_skill_path(path)
        search_repo = self._get_search_repo()

        if not await remove_from_search_index_with_retry(
            search_repo,
            normalized,
            entity_type="skill",
        ):
            logger.error(
                "Aborting skill delete for %s: search index removal failed",
                normalized,
            )
            return False

        repo = self._get_repo()
        success = await repo.delete(normalized)

        if success:
            logger.info(f"Deleted skill: {normalized}")

        return success

    async def toggle_skill(
        self,
        path: str,
        enabled: bool,
    ) -> bool:
        """Toggle skill enabled state."""
        normalized = normalize_skill_path(path)
        repo = self._get_repo()
        success = await repo.set_state(normalized, enabled)

        if success:
            # Update search index
            skill = await repo.get(normalized)
            if skill:
                try:
                    search_repo = self._get_search_repo()
                    await search_repo.index_skill(
                        path=normalized,
                        skill=skill,
                        is_enabled=enabled,
                    )
                except Exception as e:
                    logger.warning(f"Failed to update skill in search index: {e}")
            logger.info(f"Toggled skill {normalized} to enabled={enabled}")

        return success

    async def parse_skill_md(
        self,
        url: str,
        auth_scheme: str = "none",
        auth_credential: str | None = None,
        auth_header_name: str | None = None,
    ) -> dict[str, Any]:
        """Parse SKILL.md content and extract metadata.

        Args:
            url: URL to SKILL.md file
            auth_scheme: Auth scheme (none, global_credentials, bearer, api_key)
            auth_credential: Plaintext credential for bearer/api_key
            auth_header_name: Custom header name for api_key scheme

        Returns:
            Dict with parsed metadata (name, description, version, tags)
        """
        return await _parse_skill_md_content(
            url,
            auth_scheme=auth_scheme,
            auth_credential=auth_credential,
            auth_header_name=auth_header_name,
        )

    async def check_skill_health(
        self,
        path: str,
    ) -> dict[str, Any]:
        """Check skill health by performing HEAD request to SKILL.md URL.

        Returns the full probe result, but stores only a conclusive one:
        reachable, gone (404/410), or blocked by the SSRF guard. A transient
        failure leaves the stored status as it was.

        A skill with inline SKILL.md content (AgentCore federation) is healthy
        without a network call: the content route serves it from the database,
        and its ``skill_md_url`` points at that route, which answers an
        unauthenticated HEAD with 405 (issue #1952).

        Args:
            path: Skill path

        Returns:
            Dict with health status
        """
        normalized = normalize_skill_path(path)
        repo = self._get_repo()
        skill = await repo.get(normalized)

        if not skill:
            return {
                "healthy": False,
                "status_code": None,
                "error": "Skill not found",
                "response_time_ms": 0,
            }

        if skill.skill_md_content:
            result: dict[str, Any] = {
                "healthy": True,
                "status_code": None,
                "error": None,
                "response_time_ms": 0,
                "conclusive": True,
            }
        else:
            # Use raw URL for health check (more reliable, returns actual content)
            url = skill.skill_md_raw_url or skill.skill_md_url
            result = await _check_skill_health(
                str(url),
                auth_scheme=getattr(skill, "auth_scheme", "none"),
                auth_credential_encrypted=getattr(skill, "auth_credential_encrypted", None),
                auth_header_name=getattr(skill, "auth_header_name", None),
            )

        # Any caller with view access can run this check, so a failure that may
        # be transient is reported but not stored: otherwise repeating the check
        # until the forge rate-limits the registry would hide the skill.
        if result["conclusive"]:
            await self.record_skill_health(normalized, healthy=bool(result["healthy"]))
        else:
            logger.info(
                "Not storing transient health failure for skill %s: %s",
                normalized,
                result["error"],
            )
        return result

    async def record_skill_health(
        self,
        path: str,
        healthy: bool,
    ) -> None:
        """Persist a health result and the time it was observed.

        Called by the health check and by the content route, which observes
        SKILL.md reachability on every fetch.

        Args:
            path: Normalized skill path.
            healthy: Whether SKILL.md was reachable.

        Raises:
            SkillServiceError: If the repository update fails.
        """
        health_status = "healthy" if healthy else "unhealthy"
        await self._get_repo().update(
            path,
            {
                "health_status": health_status,
                "last_checked_time": datetime.now(UTC).isoformat(),
            },
        )
        logger.info(f"Updated health status for skill {path}: {health_status}")

    async def update_rating(
        self,
        path: str,
        rater: Rater,
        rating: int,
    ) -> float:
        """Update rating for a skill.

        Args:
            path: Skill path
            rater: Who is rating (username, account id and provider)
            rating: integer between 1-5

        Returns:
            Updated average rating

        Raises:
            ValueError: If skill not found or invalid rating
        """
        from . import rating_service

        normalized = normalize_skill_path(path)
        repo = self._get_repo()

        # Get existing skill
        existing_skill = await repo.get(normalized)
        if not existing_skill:
            logger.error(f"Cannot update skill at path '{normalized}': not found")
            raise ValueError(f"Skill not found at path: {normalized}")

        # Validate rating using shared service
        rating_service.validate_rating(rating)

        # Convert to dict for modification - use mode="json" to serialize HttpUrl to strings
        skill_dict = existing_skill.model_dump(mode="json")

        # Ensure rating_details is a list
        if "rating_details" not in skill_dict or skill_dict["rating_details"] is None:
            skill_dict["rating_details"] = []

        # Update rating details using shared service
        updated_details, is_new_rating = rating_service.update_rating_details(
            skill_dict["rating_details"],
            rater,
            rating,
            entity_type="skill",
            path=normalized,
        )
        skill_dict["rating_details"] = updated_details

        # Calculate average rating using shared service
        skill_dict["num_stars"] = rating_service.calculate_average_rating(
            skill_dict["rating_details"]
        )

        # Save to repository
        await repo.update(normalized, skill_dict)

        logger.info(
            f"Updated rating for skill {normalized}: user {rater.username} rated {rating}, "
            f"new average: {skill_dict['num_stars']:.2f}"
        )

        return skill_dict["num_stars"]

    async def get_rating(
        self,
        path: str,
    ) -> dict[str, Any]:
        """Get rating information for a skill.

        Args:
            path: Skill path

        Returns:
            Dict with num_stars and rating_details

        Raises:
            ValueError: If skill not found
        """
        normalized = normalize_skill_path(path)
        repo = self._get_repo()

        skill = await repo.get(normalized)
        if not skill:
            raise ValueError(f"Skill not found at path: {normalized}")

        return {
            "num_stars": skill.num_stars,
            "rating_details": skill.rating_details,
        }


# Singleton instance
_skill_service: SkillService | None = None


def get_skill_service() -> SkillService:
    """Get or create skill service singleton."""
    global _skill_service
    if _skill_service is None:
        _skill_service = SkillService()
    return _skill_service
