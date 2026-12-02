"""
Service layer for skill management.

Simplified design:
- No in-memory state duplication
- Database as source of truth
- SKILL.md URL validation on registration
"""

import asyncio
import hashlib
import json
import logging
import re
from collections import deque
from datetime import UTC, datetime
from typing import (
    Any,
)
from urllib.parse import parse_qsl, quote, unquote, urlparse

import httpx
import yaml

from ..common.log_redaction import redact_url
from ..core.config import settings
from ..core.metrics import ASSET_ID_CONFLICT_TOTAL
from ..exceptions import (
    AssetIdConflictError,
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
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillInfo,
    SkillMetadata,
    SkillRegistrationRequest,
    SkillResource,
    SkillResourceManifest,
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
    translate_skill_url,
)
from ._asset_id import resolve_asset_id
from .github_auth import github_auth_provider as _github_auth
from .visibility import can_skip_read_visibility

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Constants
URL_VALIDATION_TIMEOUT: int = 10
MAX_SKILL_FRONTMATTER_CHARS: int = 64 * 1024
MAX_SKILL_YAML_DEPTH: int = 32

# Bound resource discovery across recursive directories and pagination.
MAX_RESOURCE_TREE_PAGES: int = 100
MAX_RESOURCE_ENTRIES: int = 10000
MAX_RESOURCE_PAGE_BYTES: int = 2 * 1024 * 1024

# Statuses meaning the server does not support HEAD on this URL. The health
# check retries these with a GET whose body it never reads.
HEAD_UNSUPPORTED_STATUSES: frozenset[int] = frozenset({405, 501})

# Upstream statuses that mean SKILL.md is gone rather than briefly unreachable.
# Only these, or a blocked URL, are stored as unhealthy (issue #1952).
SKILL_MD_GONE_STATUSES: frozenset[int] = frozenset({404, 410})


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
    # Bitbucket source API URLs also work through compatible reverse proxies.
    parsed = urlparse(skill_md_url)
    bitbucket = re.fullmatch(
        r"(/2[.]0/repositories/([^/]+/[^/]+)/src/([^/]+)/)(?:(.+)/)?SKILL[.]md", parsed.path
    )
    if bitbucket and parsed.hostname and not parsed.query and not parsed.fragment:
        prefix, project, ref, skill_dir = bitbucket.groups()
        skill_dir = unquote(skill_dir or "")
        directory = quote(skill_dir, safe="/") + "/" if skill_dir else ""
        return (
            f"{parsed.scheme}://{parsed.netloc}{prefix}{directory}?pagelen=100",
            project,
            ref,
            skill_dir,
        )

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
      1. Subfolder convention (Anthropic style): use the first directory below the skill root
         when it is references/scripts/agents/assets.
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

    prefix = skill_dir + "/" if skill_dir else ""
    if prefix and not path.startswith(prefix):
        return None
    relative = path[len(prefix) :].split("/")
    # Classify by the directory below the skill root, including deeper descendants.
    if len(relative) >= 2:
        subdir = relative[0]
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


def _next_directory_page(value: str, directory_url: str) -> str:
    """Keep Bitbucket pagination on the caller's original source or proxy."""
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid pagination URL")
    current, following = urlparse(directory_url), urlparse(value)
    if (
        (following.scheme, following.netloc)
        not in {(current.scheme, current.netloc), ("https", "api.bitbucket.org")}
        or following.path != current.path
        or following.fragment
        or following.params
    ):
        raise ValueError("Pagination escaped source directory")
    query = parse_qsl(following.query, keep_blank_values=True, strict_parsing=True)
    if (
        not query
        or len(dict(query)) != len(query)
        or any(
            key not in {"page", "pagelen"}
            or not val.isascii()
            or not val.isdigit()
            or int(val) < 1
            or (key == "pagelen" and int(val) > 100)
            for key, val in query
        )
    ):
        raise ValueError("Invalid pagination parameters")
    return f"{current.scheme}://{current.netloc}{current.path}?{following.query}"


async def _fetch_resource_tree(
    client: httpx.AsyncClient, tree_url: str, skill_dir: str, headers: dict[str, str]
) -> list[dict]:
    """Normalize complete GitHub, GitLab and Bitbucket listings for classification."""
    pending = deque([(tree_url, skill_dir)])
    visited: set[str] = set()
    paths: set[str] = set()
    files = []
    entries = 0
    while pending:
        directory_url, directory = pending.popleft()
        url, total, count = directory_url, None, 0
        while url:
            if url in visited or len(visited) >= MAX_RESOURCE_TREE_PAGES:
                raise ValueError("Resource listing cycle or page limit")
            visited.add(url)
            async with client.stream(
                "GET", url, headers=headers, follow_redirects=False
            ) as response:
                if response.status_code != 200:
                    raise ValueError("Resource listing failed")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_RESOURCE_PAGE_BYTES:
                        raise ValueError("Resource listing exceeded size limit")
            payload = json.loads(body)
            directory_listing = isinstance(payload, dict) and "values" in payload
            if isinstance(payload, dict):
                if payload.get("truncated"):
                    raise ValueError("Resource listing is truncated")
                items = payload.get("values") if directory_listing else payload.get("tree")
                following = (
                    _next_directory_page(payload["next"], directory_url)
                    if "next" in payload
                    else ""
                )
                if "size" in payload:
                    size = payload["size"]
                    if type(size) is not int or size < 0 or (total is not None and total != size):
                        raise ValueError("Inconsistent resource count")
                    total = size
            else:
                items = payload
                page = response.headers.get("x-next-page", "")
                if page and (not page.isascii() or not page.isdigit() or int(page) < 1):
                    raise ValueError("Invalid resource page")
                following = _append_page_param(directory_url, page) if page else ""
            if not isinstance(items, list):
                raise ValueError("Malformed resource listing")
            count += len(items)
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("Malformed resource entry")
                path = item.get("path")
                if not isinstance(path, str):
                    raise ValueError("Invalid resource path")
                # A recursive repository tree lists the whole repository, so unrelated
                # paths must be dropped before any per-entry check; only a listing
                # scoped to the skill root escaping it is a failure.
                if skill_dir and not path.startswith(skill_dir + "/"):
                    if directory_listing:
                        raise ValueError("Resource escaped skill directory")
                    continue
                entries += 1
                if entries > MAX_RESOURCE_ENTRIES:
                    raise ValueError("Excessive resources")
                if (
                    any(p in {"", ".", ".."} for p in path.split("/"))
                    or any(c in path for c in "\\%?#")
                    or any(ord(c) < 32 or ord(c) == 127 for c in path)
                ):
                    raise ValueError("Invalid resource path")
                if directory_listing and path.rpartition("/")[0] != directory:
                    raise ValueError("Resource escaped listed directory")
                kind, size = item.get("type"), item.get("size", 0)
                if (
                    path in paths
                    or kind not in {"tree", "blob", "commit_directory", "commit_file"}
                    or type(size) is not int
                    or size < 0
                    or item.get("mode") in {"120000", "160000"}
                    or not isinstance(item.get("attributes", []), list)
                    or "link" in item.get("attributes", [])
                ):
                    raise ValueError("Invalid, linked or duplicate resource")
                paths.add(path)
                if directory_listing and kind == "commit_directory":
                    base = directory_url.split("?", 1)[0].rstrip("/")
                    pending.append(
                        (f"{base}/{quote(path.rsplit('/', 1)[-1], safe='')}/?pagelen=100", path)
                    )
                elif kind in {"blob", "commit_file"}:
                    files.append({"type": "blob", "path": path, "size": size})
            url = following
        if total is not None and count != total:
            raise ValueError("Incomplete resource listing")
    return files


async def _discover_skill_resources(
    skill_md_url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> "SkillResourceManifest | None":
    """Discover companion resource files in the skill directory.

    Calls the hosting platform's tree/directory listing API (currently
    GitHub / GHES, GitLab and Bitbucket source APIs) to find files alongside
    SKILL.md and classifies them into the resource manifest.

    Classification falls back to extension-based heuristics for skills
    that keep all files at the skill root (no references/ scripts/ etc.
    subfolders).  See :func:`_classify_resource`.

    Returns None for unsupported sources or no classified resources.
    Incomplete listings raise SkillUrlValidationError; partial manifests are never returned.
    """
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
        async with asyncio.timeout(30), guarded_async_client(timeout=15.0) as client:
            # Merge global GitHub auth headers (PAT / GitHub App) so private
            # repos and rate-limited public repos work -- but only when the
            # caller is authorized to use the shared identity (global_credentials).
            github_headers = await _github_auth.get_auth_headers(
                tree_url,
                allow_global_credentials=(auth_scheme == "global_credentials"),
            )
            merged_headers = {**github_headers, **headers}
            items = await _fetch_resource_tree(client, tree_url, skill_dir, merged_headers)
    except (ValueError, TypeError, TimeoutError, httpx.HTTPError, UrlValidationError) as e:
        raise SkillUrlValidationError(
            skill_md_url, "Resource discovery failed or incomplete"
        ) from e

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
        async with guarded_async_client() as client:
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


def _load_skill_frontmatter(frontmatter: str) -> dict[str, Any]:
    if len(frontmatter) > MAX_SKILL_FRONTMATTER_CHARS:
        return {}
    source = frontmatter + "\n"
    depth = 0
    try:
        for event in yaml.parse(source, Loader=yaml.BaseLoader):
            if isinstance(event, yaml.AliasEvent) or getattr(event, "tag", None) is not None:
                return {}
            if isinstance(event, yaml.ScalarEvent):
                event.value.encode("utf-8")
            if isinstance(event, yaml.MappingStartEvent | yaml.SequenceStartEvent):
                depth += 1
                if depth > MAX_SKILL_YAML_DEPTH:
                    return {}
            elif isinstance(event, yaml.MappingEndEvent | yaml.SequenceEndEvent):
                depth -= 1
        # BaseLoader preserves scalar text and cannot construct Python objects.
        metadata = yaml.load(source, Loader=yaml.BaseLoader)  # nosec B506 - data-only loader
    except (yaml.YAMLError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


async def _parse_skill_md_content(
    url: str,
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> dict[str, Any]:
    """Parse SKILL.md content and extract metadata.

    Parses the SKILL.md markdown file to extract:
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
    import re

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
        async with guarded_async_client() as client:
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

            content = response.text
            result: dict[str, Any] = {
                "name": None,
                "description": None,
                "version": None,
                "tags": [],
                "content_version": hashlib.sha256(response.content).hexdigest()[:16],
                "skill_md_url": user_url,
                "skill_md_raw_url": raw_url,
                "repository_url": repository_url,
            }

            # Try to parse YAML frontmatter from multiple formats:
            # 1. Standard: --- at start of file
            # 2. Code block with ---: ```yaml\n---\n...\n---\n```
            # 3. Code block without ---: ```yaml\n...\n```
            frontmatter = None
            frontmatter_end_pos = 0
            scan = content[: MAX_SKILL_FRONTMATTER_CHARS + 1]

            # Format 1: Standard frontmatter at start of file
            frontmatter_match = re.match(r"^---[^\S\n]*\n(.*?)\n---[^\S\n]*\n", scan, re.DOTALL)
            if frontmatter_match:
                frontmatter = frontmatter_match.group(1)
                frontmatter_end_pos = frontmatter_match.end()
            else:
                fence = re.search(r"```ya?ml[^\S\n]*\n", scan, re.IGNORECASE)
                if fence:
                    end = scan.find("\n```", fence.end())
                    if end != -1:
                        frontmatter = scan[fence.end() : end]
                        frontmatter = re.sub(r"^---[^\S\n]*\n|\n---[^\S\n]*$", "", frontmatter)
                        frontmatter_end_pos = end + len("\n```")

            if frontmatter:
                metadata = _load_skill_frontmatter(frontmatter)
                if metadata:
                    for key, value in metadata.items():
                        if not isinstance(key, str):
                            continue
                        key = key.lower()
                        if key in ("name", "description", "version") and isinstance(value, str):
                            result[key] = value
                        elif key == "tags":
                            if isinstance(value, str):
                                value = value.split(",")
                            if isinstance(value, list):
                                result[key] = [
                                    tag.strip()
                                    for tag in value
                                    if isinstance(tag, str) and tag.strip()
                                ]

                # Remove frontmatter from content for further parsing
                content = content[frontmatter_end_pos:]

            # Extract name from first H1 heading if not in frontmatter
            if not result["name"]:
                h1_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
                if h1_match:
                    result["name"] = h1_match.group(1).strip()

            # Extract description from first paragraph if not in frontmatter
            if not result["description"]:
                # Skip headings and find first non-empty paragraph
                lines = content.split("\n")
                paragraph_lines = []
                in_paragraph = False

                for line in lines:
                    stripped = line.strip()
                    # Skip headings and empty lines at start
                    if stripped.startswith("#"):
                        if in_paragraph:
                            break
                        continue
                    if not stripped:
                        if in_paragraph:
                            break
                        continue
                    # Skip code blocks
                    if stripped.startswith("```"):
                        if in_paragraph:
                            break
                        continue

                    in_paragraph = True
                    paragraph_lines.append(stripped)

                if paragraph_lines:
                    result["description"] = " ".join(paragraph_lines)[:500]

            # Convert name to slug format if found
            if result["name"]:
                # Convert "My Skill Name" to "my-skill-name"
                name_slug = result["name"].lower()
                name_slug = re.sub(r"[^a-z0-9]+", "-", name_slug)
                name_slug = re.sub(r"-+", "-", name_slug)
                name_slug = name_slug.strip("-")
                result["name_slug"] = name_slug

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
        async with guarded_async_client() as client:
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


async def _compute_content_integrity(
    skill_md_url: str,
    resource_manifest: "SkillResourceManifest | None",
    auth_scheme: str = "none",
    auth_credential: str | None = None,
    auth_header_name: str | None = None,
) -> ContentIntegrity | None:
    """Compute SHA-256 hashes for SKILL.md and all companion resources.

    Returns a ContentIntegrity record with per-file hashes and a composite
    hash, or None if any required file cannot be fetched.
    """
    file_hashes: list[FileHash] = []

    async def _hash_url(
        client: httpx.AsyncClient,
        url: str,
        rel_path: str,
    ) -> FileHash | None:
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
            resp = await client.get(
                fetch_url,
                headers=fetch_headers,
                follow_redirects=True,
                timeout=URL_VALIDATION_TIMEOUT,
            )
            unsafe_hop = _unsafe_redirect_target(resp)
            if unsafe_hop is not None:
                logger.warning(
                    "Integrity fetch blocked unsafe redirect to %s", redact_url(unsafe_hop)
                )
                return None
            if resp.status_code >= 400:
                logger.warning("Integrity fetch failed for %s: HTTP %s", rel_path, resp.status_code)
                return None
            digest = hashlib.sha256(resp.content).hexdigest()
            return FileHash(path=rel_path, sha256=digest, size_bytes=len(resp.content))
        except UrlValidationError as e:
            logger.warning("Integrity fetch blocked by SSRF guard for %s: %s", rel_path, e)
            return None
        except httpx.RequestError as e:
            logger.warning("Integrity fetch error for %s: %s", rel_path, e)
            return None

    async with guarded_async_client() as client:
        skill_md_hash = await _hash_url(client, skill_md_url, "SKILL.md")
        if not skill_md_hash:
            return None
        file_hashes.append(skill_md_hash)

        if resource_manifest:
            from ..utils.url_utils import derive_resource_url

            all_resources = (
                resource_manifest.references
                + resource_manifest.scripts
                + resource_manifest.agents
                + resource_manifest.assets
            )
            for res in all_resources:
                res_url = derive_resource_url(skill_md_url, res.path)
                fh = await _hash_url(client, res_url, res.path)
                if fh is None:
                    return None
                file_hashes.append(fh)

    sorted_entries = sorted(file_hashes, key=lambda h: h.path)
    composite_input = "".join(f"{h.path}:{h.sha256}" for h in sorted_entries)
    composite_hash = hashlib.sha256(composite_input.encode()).hexdigest()

    return ContentIntegrity(
        composite_hash=composite_hash,
        file_hashes=file_hashes,
        computed_at=datetime.now(UTC),
    )


async def _refresh_skill_content(
    existing: SkillCard,
    updates: dict[str, Any],
) -> None:
    """Validate replacement content and refresh its derived state before saving."""
    merged = existing.model_copy(update=updates)
    _, raw_url = translate_skill_url(str(merged.skill_md_url))
    if not _is_safe_url(raw_url):
        raise SkillUrlValidationError(raw_url, "URL failed validation")
    auth_scheme, credential, header_name = _decrypt_skill_auth(merged)
    try:
        manifest = await _discover_skill_resources(raw_url, auth_scheme, credential, header_name)
    except SkillUrlValidationError:
        raise
    except Exception as e:
        logger.warning("Resource discovery error for %s: %s", redact_url(raw_url), type(e).__name__)
        manifest = None
    integrity = await _compute_content_integrity(
        raw_url, manifest, auth_scheme, credential, header_name
    )
    if integrity is None:
        raise SkillUrlValidationError(raw_url, "Could not compute replacement content integrity")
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
    )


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
        async with guarded_async_client() as client:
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


async def _check_drift_inline(
    service: "SkillService",
    skill_path: str,
    skill: SkillCard,
    file_path: str,
    content_bytes: bytes,
) -> None:
    """Compare fetched content against the stored integrity baseline.

    Runs as a fire-and-forget background task so it never blocks the
    content response.  Updates the DB only when a change is detected
    (or when a previously-drifted file returns to its baseline).
    """
    integrity = skill.content_integrity
    if not integrity or not integrity.file_hashes:
        return

    baseline = {fh.path: fh.sha256 for fh in integrity.file_hashes}
    expected = baseline.get(file_path)
    if expected is None:
        return

    actual = hashlib.sha256(content_bytes).hexdigest()
    file_drifted = actual != expected

    previously_drifted = file_path in (integrity.drifted_files or [])
    now = datetime.now(UTC).isoformat()

    try:
        if file_drifted == previously_drifted:
            await service.update_skill(
                skill_path,
                {"content_integrity.last_drift_check": now},
            )
            return

        current_drifted = list(integrity.drifted_files or [])
        if file_drifted and file_path not in current_drifted:
            current_drifted.append(file_path)
        elif not file_drifted and file_path in current_drifted:
            current_drifted.remove(file_path)

        current_tags = list(skill.tags or [])
        drift_tag = "content-drifted"
        if current_drifted and drift_tag not in current_tags:
            current_tags.append(drift_tag)
        elif not current_drifted and drift_tag in current_tags:
            current_tags.remove(drift_tag)

        combined_updates: dict[str, Any] = {
            "content_integrity.drift_detected": bool(current_drifted),
            "content_integrity.last_drift_check": now,
            "content_integrity.drifted_files": current_drifted,
            "tags": current_tags,
        }
        await service.update_skill(skill_path, combined_updates)

        if current_drifted:
            await service.toggle_skill(skill_path, enabled=False)
            logger.warning(
                "Drift detected for %s in skill %s, skill disabled",
                file_path,
                skill_path,
            )
        else:
            await service.toggle_skill(skill_path, enabled=True)
            logger.info("Drift cleared for skill %s, skill re-enabled", skill_path)
    except Exception:
        logger.debug("Failed to persist drift state for %s", skill_path, exc_info=True)


def _build_skill_card(
    request: SkillRegistrationRequest,
    path: str,
    owner: str | None,
    content_version: str | None,
    content_updated_at: datetime | None,
    skill_md_raw_url: str | None = None,
    resource_manifest: "SkillResourceManifest | None" = None,
    content_integrity: ContentIntegrity | None = None,
) -> SkillCard:
    """Build SkillCard from registration request.

    Args:
        request: Registration request
        path: Skill path
        owner: Owner username/email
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
    ) -> SkillCard:
        """Register a new skill.

        Args:
            request: Skill registration request
            owner: Owner username/email for access control
            validate_url: Whether to validate SKILL.md URL

        Returns:
            Created SkillCard

        Raises:
            SkillUrlValidationError: If URL validation fails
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
        except SkillUrlValidationError:
            raise
        except Exception as e:
            logger.warning("Resource discovery failed for %s: %s", request.name, e)

        # Compute content integrity (SKILL.md + all resources)
        content_integrity = None
        try:
            content_integrity = await _compute_content_integrity(
                raw_url,
                resource_manifest,
                auth_scheme=getattr(request, "auth_scheme", "none"),
                auth_credential=getattr(request, "auth_credential", None),
                auth_header_name=getattr(request, "auth_header_name", None),
            )
        except Exception as e:
            logger.warning("Content integrity computation failed for %s: %s", request.name, e)

        if resource_manifest is not None and content_integrity is None:
            raise SkillUrlValidationError(raw_url, "Could not compute complete resource integrity")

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
                is_enabled=s.is_enabled,
                visibility=s.visibility,
                allowed_groups=s.allowed_groups,
                registry_name=s.registry_name,
                owner=s.owner,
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
    ) -> list[SkillInfo]:
        """List skills filtered by user's visibility access.

        Args:
            user_context: User context with groups and username
            include_disabled: Whether to include disabled skills
            tag: Filter by tag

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
        if can_skip_read_visibility(user_context):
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
        username = (user_context or {}).get("username", "")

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
                if skill.owner == username:
                    filtered.append(skill)
            elif skill.visibility == VisibilityEnum.GROUP:
                if user_groups & set(skill.allowed_groups):
                    filtered.append(skill)

        return filtered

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
    ) -> SkillCard | None:
        """Update a skill."""
        normalized = normalize_skill_path(path)
        repo = self._get_repo()

        if "skill_md_url" in updates:
            existing = existing or await repo.get(normalized)
            if existing is None:
                return None
            _, raw_url = translate_skill_url(str(updates["skill_md_url"]))
            old_raw_url = (
                existing.skill_md_raw_url or translate_skill_url(str(existing.skill_md_url))[1]
            )
            if raw_url != str(old_raw_url):
                await _refresh_skill_content(existing, updates)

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
        username: str,
        rating: int,
    ) -> float:
        """Update rating for a skill.

        Args:
            path: Skill path
            username: The user who submitted rating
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
            skill_dict["rating_details"], username, rating
        )
        skill_dict["rating_details"] = updated_details

        # Calculate average rating using shared service
        skill_dict["num_stars"] = rating_service.calculate_average_rating(
            skill_dict["rating_details"]
        )

        # Save to repository
        await repo.update(normalized, skill_dict)

        logger.info(
            f"Updated rating for skill {normalized}: user {username} rated {rating}, "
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
