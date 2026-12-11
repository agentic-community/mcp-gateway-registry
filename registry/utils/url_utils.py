"""
URL utilities for GitHub URL translation and handling.

Provides functions to translate GitHub URLs to raw content URLs,
supporting both github.com and enterprise GitHub instances.
"""

import logging
import re
from urllib.parse import (
    unquote,
    urlparse,
)

from registry.common.log_redaction import redact_url

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

# A full git commit SHA (SHA-1). A GitHub permalink pins a file to one of these.
# Raw content hosts serve a commit only at /{owner}/{repo}/{sha}/..., never under
# /refs/heads/{sha}/..., which exists for branch names alone.
GIT_COMMIT_SHA_PATTERN: str = r"[0-9a-fA-F]{40}"
_GIT_COMMIT_SHA_RE = re.compile(rf"^{GIT_COMMIT_SHA_PATTERN}$")


def _raw_ref_segment(
    ref: str,
) -> str:
    """Return the raw-URL path segment for a blob URL's ref.

    A full commit SHA is used as-is. Anything else is treated as a branch and
    kept in the ``refs/heads/{ref}`` form, so raw URLs already stored for
    branch-based skills do not change.

    Args:
        ref: The ref from a ``/blob/{ref}/`` URL (branch name or commit SHA).

    Returns:
        ``ref`` for a commit SHA, else ``refs/heads/{ref}``.
    """
    if _GIT_COMMIT_SHA_RE.match(ref):
        return ref
    return f"refs/heads/{ref}"


def _is_github_hostname(
    hostname: str,
) -> bool:
    """Check if hostname is a GitHub instance (public or enterprise).

    Args:
        hostname: The hostname to check

    Returns:
        True if the hostname appears to be a GitHub instance
    """
    hostname_lower = hostname.lower()

    # Public GitHub
    if hostname_lower in ("github.com", "raw.githubusercontent.com"):
        return True

    # Enterprise GitHub typically contains 'github' in the hostname
    # Examples: github.mycompany.com, mycompany-github.com
    if "github" in hostname_lower:
        return True

    return False


def _is_raw_github_url(
    hostname: str,
) -> bool:
    """Check if hostname is already a raw GitHub URL.

    Args:
        hostname: The hostname to check

    Returns:
        True if the hostname is a raw content URL
    """
    hostname_lower = hostname.lower()

    # Public GitHub raw URL
    if hostname_lower == "raw.githubusercontent.com":
        return True

    # Enterprise GitHub raw URLs typically have 'raw' subdomain
    # Examples: raw.github.mycompany.com
    if hostname_lower.startswith("raw.") and "github" in hostname_lower:
        return True

    return False


def _map_to_base_hostname(
    hostname: str,
) -> str:
    """Map a raw or regular GitHub hostname to the base GitHub hostname.

    Args:
        hostname: Lowercase hostname to map

    Returns:
        Base GitHub hostname for constructing repository URLs

    Examples:
        >>> _map_to_base_hostname("raw.githubusercontent.com")
        'github.com'
        >>> _map_to_base_hostname("raw.github.mycompany.com")
        'github.mycompany.com'
        >>> _map_to_base_hostname("github.com")
        'github.com'
    """
    if hostname == "raw.githubusercontent.com":
        return "github.com"

    # Enterprise raw URLs: strip "raw." prefix
    if hostname.startswith("raw.") and "github" in hostname:
        return hostname[4:]

    # Already a base hostname (github.com, github.mycompany.com, etc.)
    return hostname


def _translate_github_url_to_raw(
    url: str,
) -> str:
    """Translate a GitHub blob URL to a raw content URL.

    Handles both public GitHub and enterprise GitHub instances.

    Examples:
        - github.com/owner/repo/blob/main/path/SKILL.md
          -> raw.githubusercontent.com/owner/repo/refs/heads/main/path/SKILL.md
        - github.mycompany.com/owner/repo/blob/main/path/SKILL.md
          -> raw.github.mycompany.com/owner/repo/refs/heads/main/path/SKILL.md
        - github.com/owner/repo/blob/{40-char commit sha}/path/SKILL.md
          -> raw.githubusercontent.com/owner/repo/{sha}/path/SKILL.md

    Args:
        url: GitHub URL to translate

    Returns:
        Raw content URL
    """
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    path = parsed.path

    # Pattern: /owner/repo/blob/{branch or commit sha}/path/to/file
    blob_pattern = re.compile(r"^/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")
    match = blob_pattern.match(path)

    if not match:
        # If not a blob URL, return as-is
        logger.debug(f"URL path doesn't match blob pattern, returning as-is: {redact_url(url)}")
        return url

    owner, repo, ref, file_path = match.groups()
    ref_segment = _raw_ref_segment(ref)

    # Construct raw URL based on hostname type
    hostname_lower = hostname.lower()

    if hostname_lower == "github.com":
        # Public GitHub: use raw.githubusercontent.com
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref_segment}/{file_path}"
    else:
        # Enterprise GitHub: prepend 'raw.' to hostname
        # If hostname already starts with something, replace it
        # e.g., github.mycompany.com -> raw.github.mycompany.com
        raw_hostname = f"raw.{hostname_lower}"
        raw_url = f"https://{raw_hostname}/{owner}/{repo}/{ref_segment}/{file_path}"

    logger.debug(f"Translated GitHub URL: {redact_url(url)} -> {redact_url(raw_url)}")
    return raw_url


def translate_skill_url(
    url: str,
) -> tuple[str, str]:
    """Translate a skill URL to both user-provided and raw formats.

    This function handles:
    1. GitHub URLs (github.com/...) - translated to raw.githubusercontent.com
    2. Already raw GitHub URLs (raw.githubusercontent.com) - kept as-is
    3. Enterprise GitHub URLs (*.github.* domains) - translated to raw.*.github.*
    4. Non-GitHub URLs - used as-is for both fields

    Args:
        url: The URL provided by the user

    Returns:
        Tuple of (user_provided_url, raw_url)
        - user_provided_url: The original URL as provided
        - raw_url: The URL for fetching raw content
    """
    url = url.strip()
    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    if not hostname:
        logger.warning(f"URL has no hostname: {redact_url(url)}")
        return (url, url)

    # Check if it's a GitHub-related hostname
    if not _is_github_hostname(hostname):
        # Non-GitHub URL: use same URL for both
        logger.debug(f"Non-GitHub URL, using as-is: {redact_url(url)}")
        return (url, url)

    # Already a raw URL: keep as-is
    if _is_raw_github_url(hostname):
        logger.debug(f"Already a raw GitHub URL: {redact_url(url)}")
        return (url, url)

    # GitHub URL: translate to raw
    raw_url = _translate_github_url_to_raw(url)
    return (url, raw_url)


def extract_repository_url(
    url: str,
) -> str | None:
    """Extract the GitHub repository URL from a SKILL.md URL.

    Given a URL pointing to a file in a GitHub repository (either a blob URL
    or a raw content URL), this function extracts the base repository URL
    in the form https://{hostname}/{owner}/{repo}.

    Handles:
    - github.com blob URLs
    - raw.githubusercontent.com URLs
    - Enterprise GitHub URLs (github.mycompany.com, raw.github.mycompany.com)

    Args:
        url: URL to extract repository from

    Returns:
        Repository URL string, or None if not a GitHub URL or malformed

    Examples:
        >>> extract_repository_url("https://github.com/anthropics/skills/blob/main/SKILL.md")
        'https://github.com/anthropics/skills'
        >>> extract_repository_url("https://raw.githubusercontent.com/anthropics/skills/refs/heads/main/SKILL.md")
        'https://github.com/anthropics/skills'
        >>> extract_repository_url("https://example.com/file.md")
        None
    """
    if not url or not url.strip():
        return None

    url = url.strip()

    try:
        parsed = urlparse(url)
    except Exception:
        return None

    hostname = parsed.hostname or ""
    if not hostname:
        return None

    # Only handle GitHub hostnames
    if not _is_github_hostname(hostname):
        return None

    # Extract path segments (skip leading empty segment from leading slash)
    path_segments = [s for s in parsed.path.split("/") if s]
    if len(path_segments) < 2:
        return None

    owner = path_segments[0]
    repo = path_segments[1]

    # Map the hostname back to the base GitHub hostname
    hostname_lower = hostname.lower()
    base_hostname = _map_to_base_hostname(hostname_lower)

    return f"https://{base_hostname}/{owner}/{repo}"


def derive_resource_url(skill_md_url: str, resource_path: str) -> str:
    """Derive a resource URL by replacing the filename in a SKILL.md URL.

    Tries platform-specific derivation first (e.g. GitLab API v4), then
    falls back to simple path replacement.
    """
    try:
        from .gitlab_url_utils import derive_gitlab_resource_url

        gitlab_url = derive_gitlab_resource_url(skill_md_url, resource_path)
        if gitlab_url:
            return gitlab_url
    except ImportError:
        pass

    if "/SKILL.md" in skill_md_url:
        base = skill_md_url.rsplit("/SKILL.md", 1)[0]
        return f"{base}/{resource_path}"

    base = skill_md_url.rsplit("/", 1)[0]
    return f"{base}/{resource_path}"


def _git_host_directory_segments(
    hostname: str,
    segments: list[str],
) -> list[str]:
    """Drop the owner, repository and ref from a git host's directory segments.

    Args:
        hostname: Lowercase URL hostname.
        segments: Path segments of the directory that holds the file.

    Returns:
        The segments inside the repository. A branch or tag name that itself
        contains a slash is read as one segment only for the
        ``refs/heads/{branch}`` and ``refs/tags/{tag}`` forms, so such a ref
        leaves part of its name behind.
    """
    if _is_raw_github_url(hostname):
        rest = segments[2:]
    elif len(segments) > 2 and segments[2] in ("blob", "raw"):
        rest = segments[3:]
    else:
        return segments
    if rest[:2] in (["refs", "heads"], ["refs", "tags"]):
        return rest[3:]
    return rest[1:]


def skill_md_folder_name(
    url: str,
) -> str | None:
    """Name the folder that holds the SKILL.md a URL points at.

    Reads GitLab raw and API v4 file URLs, GitHub (public and enterprise) raw
    and blob URLs, and any other URL by its parent path segment.

    Args:
        url: The SKILL.md URL, normally the raw URL.

    Returns:
        The folder name, or None when the file sits at the root of its
        repository or host, where no folder names the skill.

    Example:
        >>> skill_md_folder_name("https://raw.githubusercontent.com/o/r/main/skills/pdf/SKILL.md")
        'pdf'
        >>> skill_md_folder_name("https://raw.githubusercontent.com/o/r/main/SKILL.md") is None
        True
    """
    from .gitlab_url_utils import parse_gitlab_url

    # A /-/raw/ URL's query and fragment are not part of its file path.
    gitlab_url = url.split("#", 1)[0].split("?", 1)[0] if "/-/raw/" in url else url
    gitlab = parse_gitlab_url(gitlab_url)
    if gitlab is not None:
        directory = [segment for segment in gitlab.file_dir.split("/") if segment]
        return directory[-1] if directory else None

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    segments = [unquote(segment) for segment in parsed.path.split("/") if segment]
    directory = segments[:-1]
    if _is_github_hostname(hostname):
        directory = _git_host_directory_segments(hostname, directory)
    return directory[-1] if directory else None
