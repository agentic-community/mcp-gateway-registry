"""Unit tests for servers/mcpgw/skills_provider.py and its wiring in server.py."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import skills_provider
from fastmcp.exceptions import ResourceError
from fastmcp.skills.provider import SkillManifestProvider
from skills_fakes import (
    FRONTMATTER,
    SCRIPT,
    file_entry,
)

MCPGW_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MCPGW_DIR.parents[1]


def _ctx_with_headers(
    headers: dict[str, str] | None,
):
    """A stand-in fastmcp Context whose request carries ``headers``."""
    request = SimpleNamespace(headers=headers) if headers is not None else None
    return SimpleNamespace(request_context=SimpleNamespace(request=request))


def _entry(
    **overrides,
) -> dict:
    entry = {
        "name": "pdf-tools",
        "path": "/skills/pdf-tools",
        "frontmatter": dict(FRONTMATTER),
        "files": [file_entry("SKILL.md", b"x"), file_entry("scripts/extract.py", SCRIPT)],
    }
    entry.update(overrides)
    return entry


def _import_server_with_env(
    env: dict[str, str],
    code: str,
) -> subprocess.CompletedProcess:
    """Import server.py in a fresh interpreter, because it reads env at import."""
    full_env = {**os.environ, **env}
    full_env.pop("PYTHONPATH", None)
    full_env.pop("VIRTUAL_ENV", None)
    return subprocess.run(  # nosec B603 - fixed interpreter and test-authored code
        [sys.executable, "-c", f"import server\n{code}"],
        cwd=MCPGW_DIR,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestBearer:
    def test_prefers_x_authorization(self):
        ctx = _ctx_with_headers(
            {"x-authorization": "Bearer gateway", "authorization": "Bearer other"}
        )
        assert skills_provider._bearer_from_request(ctx) == "gateway"

    def test_falls_back_to_authorization(self):
        ctx = _ctx_with_headers({"authorization": "Bearer only"})
        assert skills_provider._bearer_from_request(ctx) == "only"

    @pytest.mark.parametrize(
        "headers", [None, {}, {"authorization": "Basic abc"}, {"x-authorization": "Bearer "}]
    )
    def test_fails_closed_without_bearer(self, headers):
        with pytest.raises(ResourceError):
            skills_provider._bearer_from_request(_ctx_with_headers(headers))

    def test_headers_never_use_a_shared_identity(self, monkeypatch):
        monkeypatch.setenv("REGISTRY_API_TOKEN", "shared-admin-token")
        ctx = _ctx_with_headers({"x-authorization": "Bearer caller"})
        headers = skills_provider._caller_registry_headers(ctx, "https://gw.example.com")
        assert headers["X-Authorization"] == "Bearer caller"
        assert "Authorization" not in headers
        assert "shared-admin-token" not in json.dumps(headers)


class TestManifests:
    def test_builds_digests_sizes_and_paths(self):
        manifests, paths = skills_provider._manifests_from_response({"skills": [_entry()]})
        manifest = manifests["pdf-tools"]
        assert manifest.files["scripts/extract.py"].digest.startswith("sha256:")
        assert manifest.files["scripts/extract.py"].size == len(SCRIPT)
        assert paths == {"pdf-tools": "/skills/pdf-tools"}

    def test_one_bad_entry_does_not_empty_the_list(self):
        bad = _entry(name="bad-skill", frontmatter={"name": "bad-skill"})
        manifests, _ = skills_provider._manifests_from_response({"skills": [bad, _entry()]})
        assert list(manifests) == ["pdf-tools"]

    def test_validation_log_carries_no_frontmatter_text(self, caplog):
        private_text = "do-not-log-this-description" * 50
        bad = _entry(frontmatter={"name": "pdf-tools", "description": private_text})
        with caplog.at_level(logging.WARNING, logger="skills_provider"):
            skills_provider._manifests_from_response({"skills": [bad]})
        assert "Skipping skill" in caplog.text
        assert "do-not-log-this" not in caplog.text

    @pytest.mark.parametrize("path", ["/api/admin", "skills/x", "/other/pdf-tools"])
    def test_rejects_paths_outside_skills(self, path):
        manifests, _ = skills_provider._manifests_from_response({"skills": [_entry(path=path)]})
        assert manifests == {}

    def test_unexpected_response_is_an_error(self):
        with pytest.raises(ResourceError):
            skills_provider._manifests_from_response({"items": []})


class TestCheckBytes:
    def _resource(self, content: bytes):
        file = SimpleNamespace(
            **{"digest": file_entry("f", content)["sha256"], "size": len(content)}
        )
        file.digest = f"sha256:{file.digest}"
        return SimpleNamespace(skill_path="pdf-tools", file_path="f", file=file)

    def test_accepts_matching_bytes(self):
        skills_provider._check_bytes(self._resource(b"abc"), b"abc")

    def test_rejects_size_mismatch(self):
        with pytest.raises(ResourceError, match="changed since it was listed"):
            skills_provider._check_bytes(self._resource(b"abc"), b"abcd")

    def test_rejects_digest_mismatch(self):
        with pytest.raises(ResourceError, match="changed since it was listed"):
            skills_provider._check_bytes(self._resource(b"abc"), b"abd")


class TestFastmcpPins:
    def test_list_resources_override_still_exists(self):
        """Fails if a fastmcp upgrade renames the private method we override."""
        assert "_list_resources" in vars(SkillManifestProvider)
        assert "_list_resources" in vars(skills_provider.RegistrySkillsProvider)


class TestServerWiring:
    def test_uses_shared_network_helper_from_checkout(self):
        result = _import_server_with_env(
            {"MCPGW_SKILLS_EXTENSION_ENABLED": ""},
            "from http_pool import unwrap_embedded_ipv4\n"
            "from common.net import ip_address\n"
            "assert unwrap_embedded_ipv4 is ip_address.unwrap_embedded_ipv4\n"
            "print(ip_address.__file__)",
        )
        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip().splitlines()[-1]).resolve() == (
            REPO_ROOT / "common" / "net" / "ip_address.py"
        )

    def test_off_by_default(self):
        result = _import_server_with_env(
            {"MCPGW_SKILLS_EXTENSION_ENABLED": ""},
            "print(server.MCPGW_SKILLS_EXTENSION_ENABLED, server.mcp._list_page_size, "
            "list(server.mcp._extensions), server.mcp.provider_error_strategy)",
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().splitlines()[-1] == "False None [] warn"

    def test_on_adds_provider_page_size_and_raise_strategy(self):
        result = _import_server_with_env(
            {"MCPGW_SKILLS_EXTENSION_ENABLED": "true"},
            "print(server.mcp._list_page_size, list(server.mcp._extensions), "
            "server.mcp.provider_error_strategy, "
            "[type(p).__name__ for p in server.mcp.providers])",
        )
        assert result.returncode == 0, result.stderr
        last = result.stdout.strip().splitlines()[-1]
        assert last.startswith("100 ['io.modelcontextprotocol/skills'] raise")
        assert "RegistrySkillsProvider" in last

    def test_typo_stops_startup(self):
        result = _import_server_with_env({"MCPGW_SKILLS_EXTENSION_ENABLED": "ture"}, "")
        assert result.returncode != 0
        assert "MCPGW_SKILLS_EXTENSION_ENABLED must be true or false" in result.stderr

    def test_no_response_caching_configured(self):
        result = _import_server_with_env(
            {"MCPGW_SKILLS_EXTENSION_ENABLED": "true"},
            "print(server.mcp._mcp_server.cache_hints, "
            "[type(m).__name__ for m in server.mcp.middleware])",
        )
        assert result.returncode == 0, result.stderr
        last = result.stdout.strip().splitlines()[-1]
        assert last.startswith("{}")
        assert "Caching" not in last

    def test_shared_identity_is_reported_not_used(self):
        result = _import_server_with_env(
            {"MCPGW_SKILLS_EXTENSION_ENABLED": "true", "REGISTRY_API_TOKEN": "shared"},
            "",
        )
        assert result.returncode == 0, result.stderr
        assert "REGISTRY_API_TOKEN and M2M credentials are not used for skills" in (
            result.stdout + result.stderr
        )
