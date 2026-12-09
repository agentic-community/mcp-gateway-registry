"""A fake registry for the skills provider tests.

The fake answers the two registry calls the provider makes, the manifests
list and a base64 content read, from an in-memory set of skill files, and
records every request so tests can check the headers and URLs.
"""

import base64
import hashlib
from typing import Any

import httpx

SKILL_MD = (
    b"---\n"
    b"name: pdf-tools\n"
    b"description: Fill and extract PDF forms.\n"
    b"metadata:\n"
    b"  version: 1.0\n"
    b'  beta: "yes"\n'
    b"---\n"
    b"# PDF tools\n\nRun scripts/extract.py.\n"
)
SCRIPT = b"print('extract')\n"
FRONTMATTER: dict[str, Any] = {
    "name": "pdf-tools",
    "description": "Fill and extract PDF forms.",
    "metadata": {"version": 1.0, "beta": "yes"},
}


def file_entry(
    path: str,
    content: bytes,
) -> dict[str, Any]:
    """One manifest file entry for exact bytes."""
    return {
        "path": path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }


class FakeRegistry:
    """Serves skills by registry path and records requests."""

    def __init__(self) -> None:
        self.files: dict[str, dict[str, bytes]] = {
            "/skills/pdf-tools": {"SKILL.md": SKILL_MD, "scripts/extract.py": SCRIPT},
        }
        self.entries: list[dict[str, Any]] = [
            {
                "name": "pdf-tools",
                "path": "/skills/pdf-tools",
                "frontmatter": dict(FRONTMATTER),
                "files": [
                    file_entry("SKILL.md", SKILL_MD),
                    file_entry("scripts/extract.py", SCRIPT),
                ],
            }
        ]
        self.requests: list[dict[str, Any]] = []
        self.content_status: int = 200

    async def request(
        self,
        client: Any,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        timeout: float | None = None,
        on_reset: Any = None,
    ) -> httpx.Response:
        """Stand-in for http_pool.request_with_reconnect."""
        self.requests.append({"method": method, "url": url, "headers": headers, "params": params})
        request = httpx.Request(method, url)
        path = httpx.URL(url).path
        if path == "/api/skills/mcp-manifests":
            return httpx.Response(
                200, json={"skills": self.entries, "skipped_count": 0}, request=request
            )
        if path.startswith("/api/skills/") and path.endswith("/content"):
            return self._content(path, params or {}, request)
        return httpx.Response(404, json={"detail": "not found"}, request=request)

    def _content(
        self,
        path: str,
        params: dict[str, str],
        request: httpx.Request,
    ) -> httpx.Response:
        if self.content_status != 200:
            return httpx.Response(self.content_status, json={"detail": "x"}, request=request)
        registry_path = path.removeprefix("/api").removesuffix("/content")
        files = self.files.get(registry_path)
        name = params.get("resource", "SKILL.md")
        if files is None or name not in files or params.get("encoding") != "base64":
            return httpx.Response(404, json={"detail": "not found"}, request=request)
        content = files[name]
        body = {
            "content_base64": base64.b64encode(content).decode("ascii"),
            "encoding": "base64",
            "size_bytes": len(content),
            "path": name,
        }
        return httpx.Response(200, json=body, request=request)
