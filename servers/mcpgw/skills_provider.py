"""
Serve registry skills through the MCP Skills extension (SEP-2640).

``RegistrySkillsProvider`` plugs into fastmcp's skills support. When it is
added to the server, fastmcp declares ``io.modelcontextprotocol/skills`` and
answers ``skills/list``, ``skills/get`` and ``resources/read`` on ``skill://``
URIs. fastmcp-slim 4.2.0 serves the two skills methods only on MCP protocol
revision 2026-07-28; ``resources/read`` works on every revision.

Every registry call carries the caller's own bearer token, never a shared
service identity, so each caller sees exactly the skills the registry lets
them read. The registry decides which skills are listed
(``GET /api/skills/mcp-manifests``); this module turns that list into
fastmcp manifests and fetches file bytes on demand, refusing any bytes that
do not match the listed size and SHA-256.

Spec: https://modelcontextprotocol.io/seps/2640-skills-extension
"""

import base64
import hashlib
import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from fastmcp import Context
from fastmcp.exceptions import ResourceError
from fastmcp.server.dependencies import get_context
from fastmcp.skills import (
    SkillFrontmatter,
    SkillManifest,
)
from fastmcp.skills.provider import (
    SkillFileResource,
    SkillManifestProvider,
)
from fastmcp.skills.skill import SkillFile
from http_pool import (
    request_with_reconnect,
    shared_async_client,
)
from pydantic import ValidationError

logger = logging.getLogger(__name__)


# Constants
MANIFESTS_PATH: str = "/api/skills/mcp-manifests"
SKILL_MD_PATH: str = "SKILL.md"
REGISTRY_TIMEOUT_SECONDS: float = 30.0
REGISTRY_PATHS_STATE_KEY: str = "mcpgw_skills_registry_paths"
SKILL_PATH_PREFIX: str = "/skills/"
# Matches the registry's skill name rule and get_skill_content's check.
SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*\Z")


def _bearer_from_request(
    ctx: Context,
) -> str:
    """Return the caller's bearer token, reading X-Authorization first.

    The auth server's /validate authenticates X-Authorization before
    Authorization, so reading them in the same order lists skills for the
    credential the gateway authorized.

    Raises:
        ResourceError: The request carries no bearer token.
    """
    request = None
    try:
        request = ctx.request_context.request if ctx.request_context else None
    except (AttributeError, RuntimeError, ValueError):
        request = None
    headers = getattr(request, "headers", None)
    if headers is None:
        raise ResourceError("Skills need an authenticated HTTP request")
    for name in ("x-authorization", "authorization"):
        value = headers.get(name)
        if value and value.lower().startswith("bearer ") and value[7:].strip():
            return value[7:].strip()
    raise ResourceError("Skills need a bearer token in X-Authorization or Authorization")


def _caller_registry_headers(
    ctx: Context,
    external_url: str,
) -> dict[str, str]:
    """Registry headers that carry only the caller's own bearer token."""
    headers = {"X-Authorization": f"Bearer {_bearer_from_request(ctx)}"}
    if external_url:
        parsed = urlparse(external_url)
        if parsed.hostname:
            headers["X-Forwarded-Host"] = parsed.netloc
            headers["X-Forwarded-Proto"] = parsed.scheme or "https"
    return headers


def _manifest_from_entry(
    entry: dict[str, Any],
) -> tuple[str, str, SkillManifest]:
    """Build one fastmcp manifest from a registry entry.

    Returns:
        (skill name, registry path, manifest)

    Raises:
        ValueError, ValidationError: The entry is malformed.
    """
    name = entry["name"]
    path = entry["path"]
    if not isinstance(name, str) or not SKILL_NAME_PATTERN.match(name):
        raise ValueError("skill name does not match the name rule")
    if not isinstance(path, str) or not path.startswith(SKILL_PATH_PREFIX):
        raise ValueError("registry path does not start with /skills/")
    files = {
        item["path"]: SkillFile(digest=f"sha256:{item['sha256']}", size=item["size_bytes"])
        for item in entry["files"]
    }
    manifest = SkillManifest(
        frontmatter=SkillFrontmatter.model_validate(entry["frontmatter"]),
        files=files,
    )
    return name, path, manifest


def _manifests_from_response(
    data: Any,
) -> tuple[dict[str, SkillManifest], dict[str, str]]:
    """Turn the registry's manifests response into fastmcp manifests.

    One malformed entry is logged and left out; it never empties the list.

    Returns:
        (manifests keyed by skill name, registry path keyed by skill name)
    """
    if not isinstance(data, dict) or not isinstance(data.get("skills"), list):
        raise ResourceError("Registry returned an unexpected skills manifest response")
    manifests: dict[str, SkillManifest] = {}
    registry_paths: dict[str, str] = {}
    for entry in data["skills"]:
        name = entry.get("name") if isinstance(entry, dict) else None
        try:
            name, path, manifest = _manifest_from_entry(entry)
        except ValidationError as e:
            # Locations only: the input holds frontmatter text.
            locations = [error["loc"] for error in e.errors(include_input=False)]
            logger.warning(f"Skipping skill {name!r}: invalid manifest at {locations}")
            continue
        except (KeyError, TypeError, ValueError) as e:
            logger.warning(f"Skipping skill {name!r}: malformed entry ({type(e).__name__})")
            continue
        manifests[name] = manifest
        registry_paths[name] = path
    logger.info(f"Skills manifests loaded: {len(manifests)} skills")
    return manifests, registry_paths


def _check_bytes(
    resource: SkillFileResource,
    content: bytes,
) -> None:
    """Refuse bytes that differ from the caller's listing.

    Raises:
        ResourceError: The size or the SHA-256 differs.
    """
    expected_digest = resource.file.digest.removeprefix("sha256:")
    actual_digest = hashlib.sha256(content).hexdigest()
    if len(content) == resource.file.size and actual_digest == expected_digest:
        return
    logger.warning(
        f"Skill file changed since listing: {resource.skill_path}/{resource.file_path} "
        f"(expected {resource.file.size} bytes, got {len(content)})"
    )
    raise ResourceError(
        f"skill://{resource.skill_path}/{resource.file_path} changed since it was listed; "
        "call skills/get to refresh"
    )


class RegistrySkillsProvider(SkillManifestProvider):
    """Serve the caller's registry skills through the MCP Skills extension."""

    def __init__(
        self,
        registry_url: str,
        external_url: str,
        on_reset: Any = None,
    ) -> None:
        """Create the provider.

        Args:
            registry_url: Internal registry base URL (nginx in front of the registry).
            external_url: Public registry URL, sent as X-Forwarded-Host/Proto.
            on_reset: Callback for a pooled-connection reset, for metrics.
        """
        super().__init__()
        self._registry_url = registry_url.rstrip("/")
        self._external_url = external_url
        self._on_reset = on_reset

    async def _get_json(
        self,
        path: str,
        params: dict[str, str] | None,
    ) -> Any:
        """GET a registry path as the caller and return the JSON body.

        Raises:
            ResourceError: The registry answered with an error or not JSON.
        """
        ctx = get_context()
        headers = _caller_registry_headers(ctx, self._external_url)
        try:
            response = await request_with_reconnect(
                shared_async_client(),
                "GET",
                f"{self._registry_url}{path}",
                headers=headers,
                params=params,
                timeout=REGISTRY_TIMEOUT_SECONDS,
                on_reset=self._on_reset,
            )
        except httpx.HTTPError as e:
            logger.error(f"Registry call failed for {path}: {type(e).__name__}")
            raise ResourceError(f"Registry unavailable for {path}") from e
        if response.status_code == 409:
            raise ResourceError(
                "The skill's content changed since its baseline and the registry disabled it; "
                "call skills/list to refresh"
            )
        if response.status_code >= 400:
            logger.error(f"Registry returned HTTP {response.status_code} for {path}")
            raise ResourceError(f"Registry returned HTTP {response.status_code} for {path}")
        try:
            return response.json()
        except ValueError as e:
            raise ResourceError(f"Registry returned a non-JSON response for {path}") from e

    async def load_manifests(self) -> dict[str, SkillManifest]:
        """Fetch the caller's manifests from the registry.

        fastmcp calls this once per MCP request. The name-to-path map goes in
        request-scoped state, so it lives exactly as long as the manifests.
        """
        data = await self._get_json(MANIFESTS_PATH, params=None)
        manifests, registry_paths = _manifests_from_response(data)
        await get_context().set_state(
            REGISTRY_PATHS_STATE_KEY,
            registry_paths,
            serializable=False,
        )
        return manifests

    async def _registry_path_for(
        self,
        name: str,
    ) -> str:
        """Return the registry path of a skill in this request's listing."""
        if not SKILL_NAME_PATTERN.match(name):
            raise ResourceError(f"Unknown skill: {name}")
        paths = await get_context().get_state(REGISTRY_PATHS_STATE_KEY)
        if not isinstance(paths, dict):
            await self.load_manifests()
            paths = await get_context().get_state(REGISTRY_PATHS_STATE_KEY) or {}
        path = paths.get(name)
        if not isinstance(path, str) or not path.startswith(SKILL_PATH_PREFIX):
            raise ResourceError(f"Unknown skill: {name}")
        return path

    async def read_file(
        self,
        resource: SkillFileResource,
    ) -> bytes:
        """Fetch one file's exact bytes and check them against the listing."""
        registry_path = await self._registry_path_for(resource.skill_path)
        params = {"encoding": "base64"}
        if resource.file_path != SKILL_MD_PATH:
            params["resource"] = resource.file_path
        data = await self._get_json(f"/api{registry_path}/content", params=params)
        encoded = data.get("content_base64") if isinstance(data, dict) else None
        if not isinstance(encoded, str):
            raise ResourceError("Registry returned no file bytes")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as e:
            raise ResourceError("Registry returned invalid base64 file bytes") from e
        _check_bytes(resource, content)
        return content

    async def _list_resources(self) -> list:
        """Keep skill files out of resources/list; clients reach them through skills/list.

        Overrides a private fastmcp method (fastmcp-slim 4.2.0). The provider
        tests fail if a fastmcp upgrade renames it.
        """
        return []
