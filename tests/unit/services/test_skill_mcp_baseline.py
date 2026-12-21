"""Baseline handling for the MCP Skills extension (issue #1989).

Covers the frontmatter stored with a new baseline, keeping the baseline in step
with a refreshed manifest, the reserved skill name, and the audit URI for
skills/get.
"""

import hashlib
import json
from unittest.mock import AsyncMock, patch

import pytest

from registry.audit.mcp_logger import MCPLogger
from registry.schemas.skill_models import (
    ContentIntegrity,
    FileHash,
    SkillCard,
    SkillRegistrationRequest,
    SkillResource,
    SkillResourceManifest,
)
from registry.services import skill_service
from registry.services.skill_service import SkillService

SKILL_MD: bytes = b"---\nname: pdf-tools\ndescription: d\nmetadata:\n  version: 1.0\n---\nbody"


def _sha(
    content: bytes,
) -> str:
    return hashlib.sha256(content).hexdigest()


def _card(
    manifest_paths: list[str],
    hashed_paths: list[str],
) -> SkillCard:
    return SkillCard(
        path="/skills/pdf-tools",
        name="pdf-tools",
        description="d",
        skill_md_url="https://example.com/SKILL.md",
        skill_md_raw_url="https://raw.example.com/s/SKILL.md",
        resource_manifest=SkillResourceManifest(
            scripts=[SkillResource(path=p, type="script") for p in manifest_paths]
        ),
        content_integrity=ContentIntegrity(
            composite_hash="0" * 64,
            file_hashes=[FileHash(path=p, sha256="1" * 64, size_bytes=1) for p in hashed_paths],
        ),
    )


@pytest.mark.unit
@pytest.mark.asyncio
class TestComputeIntegrityStoresFrontmatter:
    async def test_frontmatter_parsed_from_hashed_bytes(self):
        async def fake_fetch(client, url, rel_path, *args):
            return SKILL_MD if rel_path == "SKILL.md" else b"script"

        with patch.object(skill_service, "_fetch_bytes_for_hash", fake_fetch):
            integrity = await skill_service._compute_content_integrity(
                "https://raw.example.com/s/SKILL.md",
                SkillResourceManifest(scripts=[SkillResource(path="run.py", type="script")]),
            )
        assert integrity.skill_md_frontmatter == {
            "name": "pdf-tools",
            "description": "d",
            "metadata": {"version": 1.0},
        }
        assert integrity.skill_md_frontmatter_problem is None
        assert {h.path: h.sha256 for h in integrity.file_hashes}["SKILL.md"] == _sha(SKILL_MD)

    async def test_ambiguous_frontmatter_stores_problem(self):
        async def fake_fetch(client, url, rel_path, *args):
            return b"---\nname: a\nbeta: yes\n---\n"

        with patch.object(skill_service, "_fetch_bytes_for_hash", fake_fetch):
            integrity = await skill_service._compute_content_integrity("https://x/SKILL.md", None)
        assert integrity.skill_md_frontmatter is None
        assert integrity.skill_md_frontmatter_problem == "frontmatter_ambiguous: yes"


@pytest.mark.unit
@pytest.mark.asyncio
class TestSyncBaselineWithManifest:
    async def _sync(self, card, fetched):
        service = SkillService()
        service.update_skill = AsyncMock(return_value=card)

        async def fake_fetch(client, url, rel_path, *args):
            return fetched.get(rel_path)

        with patch.object(skill_service, "_fetch_bytes_for_hash", fake_fetch):
            result = await service.sync_baseline_with_manifest(card)
        return result, service.update_skill

    async def test_hashes_new_file_and_drops_removed(self):
        card = _card(manifest_paths=["new.py"], hashed_paths=["SKILL.md", "gone.py"])
        (hashed, failed), update = await self._sync(card, {"new.py": b"new"})
        assert (hashed, failed) == (["new.py"], [])
        stored = update.await_args.args[1]["content_integrity"]
        paths = {h["path"]: h["sha256"] for h in stored["file_hashes"]}
        assert paths == {"SKILL.md": "1" * 64, "new.py": _sha(b"new")}

    async def test_keeps_existing_hashes(self):
        card = _card(manifest_paths=["a.py", "b.py"], hashed_paths=["SKILL.md", "a.py"])
        _, update = await self._sync(card, {"b.py": b"b"})
        stored = update.await_args.args[1]["content_integrity"]
        assert {h["path"]: h["sha256"] for h in stored["file_hashes"]}["a.py"] == "1" * 64

    async def test_newly_listed_files_do_not_change_drift_or_enabled_state(self):
        card = _card(manifest_paths=["a.py", "phases/P1.md"], hashed_paths=["SKILL.md", "a.py"])
        _, update = await self._sync(card, {"phases/P1.md": b"p"})
        written = update.await_args.args[1]
        assert set(written) == {"content_integrity"}
        stored = written["content_integrity"]
        assert {h["path"] for h in stored["file_hashes"]} == {"SKILL.md", "a.py", "phases/P1.md"}
        assert stored["drift_detected"] is False
        assert stored["drifted_files"] == []

    async def test_reports_unreachable_file(self):
        card = _card(manifest_paths=["a.py"], hashed_paths=["SKILL.md"])
        (hashed, failed), _ = await self._sync(card, {})
        assert (hashed, failed) == ([], ["a.py"])

    async def test_no_change_no_write(self):
        card = _card(manifest_paths=["a.py"], hashed_paths=["SKILL.md", "a.py"])
        result, update = await self._sync(card, {})
        assert result == ([], [])
        update.assert_not_awaited()

    async def test_no_baseline_is_left_to_backfill(self):
        card = _card(manifest_paths=["a.py"], hashed_paths=[])
        card.content_integrity = None
        result, update = await self._sync(card, {"a.py": b"a"})
        assert result == ([], [])
        update.assert_not_awaited()


@pytest.mark.unit
def test_reserved_name_rejected():
    with pytest.raises(ValueError, match="reserved"):
        SkillRegistrationRequest(name="mcp-manifests", skill_md_url="https://example.com/SKILL.md")


@pytest.mark.unit
def test_audit_logs_skills_get_uri():
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "skills/get",
            "params": {"uri": "skill://pdf-tools/SKILL.md"},
        }
    ).encode()
    result = MCPLogger(None).parse_jsonrpc_body(body)
    assert result["method"] == "skills/get"
    assert result["resource_uri"] == "skill://pdf-tools/SKILL.md"
