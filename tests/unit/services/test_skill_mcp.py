"""Tests for the MCP Skills extension listing rules (registry/services/skill_mcp.py)."""

import copy
from typing import Any

import pytest

from registry.services import skill_mcp
from registry.services.skill_mcp import (
    MCP_REASON_TEXTS,
    baseline_gaps,
    mcp_manifest_from_doc,
    mcp_skip_reason_key,
    mcp_skip_reason_text,
    problem_text,
    strip_mcp_frontmatter,
)

SHA_A: str = "a" * 64
SHA_B: str = "b" * 64


def _doc(
    **overrides: Any,
) -> dict[str, Any]:
    """A raw skill document that the listing serves."""
    doc: dict[str, Any] = {
        "path": "/skills/pdf-tools",
        "name": "pdf-tools",
        "tags": [],
        "is_enabled": True,
        "resource_manifest": {
            "scripts": [{"path": "scripts/extract.py", "type": "script"}],
            "references": [],
            "assets": [],
            "agents": [],
        },
        "content_integrity": {
            "composite_hash": "c" * 64,
            "file_hashes": [
                {"path": "SKILL.md", "sha256": SHA_A, "size_bytes": 10},
                {"path": "scripts/extract.py", "sha256": SHA_B, "size_bytes": 20},
            ],
            "drift_detected": False,
            "skill_md_frontmatter": {"name": "pdf-tools", "description": "Fill PDF forms."},
            "skill_md_frontmatter_problem": None,
        },
    }
    doc.update(overrides)
    return doc


def _integrity(
    doc: dict[str, Any],
) -> dict[str, Any]:
    return doc["content_integrity"]


@pytest.mark.unit
class TestSkipReason:
    def test_served(self):
        assert mcp_skip_reason_key(_doc()) is None

    def test_missing_doc_reads_as_disabled(self):
        assert mcp_skip_reason_key(None) == skill_mcp.REASON_DISABLED

    def test_disabled(self):
        assert mcp_skip_reason_key(_doc(is_enabled=False)) == skill_mcp.REASON_DISABLED

    def test_security_pending_skipped_whatever_block_setting(self):
        assert (
            mcp_skip_reason_key(_doc(tags=["security-pending"]))
            == skill_mcp.REASON_SECURITY_PENDING
        )

    def test_no_baseline(self):
        assert mcp_skip_reason_key(_doc(content_integrity=None)) == skill_mcp.REASON_NO_BASELINE

    def test_drift_reported_before_disabled(self):
        """The registry disables a drifted skill; the reason must still say drift."""
        doc = _doc(is_enabled=False, tags=["content-drifted"])
        _integrity(doc)["drift_detected"] = True
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_DRIFTED

    def test_security_pending_reported_before_disabled(self):
        """block_unsafe_skills disables an unsafe skill; the reason must still say why."""
        doc = _doc(is_enabled=False, tags=["security-pending"])
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_SECURITY_PENDING

    def test_disabled_without_baseline_reports_disabled(self):
        assert mcp_skip_reason_key(_doc(is_enabled=False, content_integrity=None)) == (
            skill_mcp.REASON_DISABLED
        )

    def test_drifted(self):
        doc = _doc()
        _integrity(doc)["drift_detected"] = True
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_DRIFTED

    def test_baseline_predating_feature(self):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"] = None
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_FRONTMATTER_NOT_PARSED

    def test_stored_problem_is_the_reason(self):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"] = None
        _integrity(doc)["skill_md_frontmatter_problem"] = "frontmatter_ambiguous: yes"
        assert mcp_skip_reason_key(doc) == "frontmatter_ambiguous"

    def test_name_mismatch(self):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"]["name"] = "pdf"
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_NAME_MISMATCH

    @pytest.mark.parametrize(
        "field,value",
        [
            ("description", ""),
            ("description", "x" * 1025),
            ("license", 3),
            ("compatibility", ""),
            ("allowed-tools", [1]),
            ("metadata", "not-a-map"),
        ],
    )
    def test_invalid_agent_skills_fields(self, field, value):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"][field] = value
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_FRONTMATTER_INVALID

    def test_incomplete_baseline(self):
        doc = _doc()
        _integrity(doc)["file_hashes"] = _integrity(doc)["file_hashes"][:1]
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_INCOMPLETE_BASELINE

    def test_extra_hashes(self):
        doc = _doc()
        _integrity(doc)["file_hashes"].append({"path": "old.md", "sha256": SHA_A, "size_bytes": 1})
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_EXTRA_HASHES

    def test_too_many_files(self):
        doc = _doc()
        _integrity(doc)["file_hashes"][0]["size_bytes"] = 17 * 1024 * 1024
        assert mcp_skip_reason_key(doc) == skill_mcp.REASON_TOO_MANY_FILES

    def test_inline_with_companion_files(self):
        assert mcp_skip_reason_key(_doc(skill_md_content="---\n---")) == (
            skill_mcp.REASON_INLINE_WITH_RESOURCES
        )

    def test_inline_with_skill_md_only_is_served(self):
        doc = _doc(skill_md_content="x", resource_manifest=None)
        _integrity(doc)["file_hashes"] = _integrity(doc)["file_hashes"][:1]
        assert mcp_skip_reason_key(doc) is None


@pytest.mark.unit
class TestReasonText:
    def test_every_key_has_text(self):
        for key in MCP_REASON_TEXTS:
            assert mcp_skip_reason_text(_doc(), key, include_detail=False) == MCP_REASON_TEXTS[key]

    def test_detail_lists_missing_files(self):
        doc = _doc()
        _integrity(doc)["file_hashes"] = _integrity(doc)["file_hashes"][:1]
        text = mcp_skip_reason_text(doc, skill_mcp.REASON_INCOMPLETE_BASELINE, include_detail=True)
        assert text.endswith(": scripts/extract.py")

    def test_ambiguous_detail_only_when_allowed(self):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"] = None
        _integrity(doc)["skill_md_frontmatter_problem"] = "frontmatter_ambiguous: yes"
        with_detail = mcp_skip_reason_text(doc, "frontmatter_ambiguous", include_detail=True)
        without = mcp_skip_reason_text(doc, "frontmatter_ambiguous", include_detail=False)
        assert with_detail.endswith(": yes")
        assert "yes" not in without.split(";")[-1].split(":")[-1]
        assert without == MCP_REASON_TEXTS["frontmatter_ambiguous"]

    def test_name_mismatch_detail(self):
        doc = _doc()
        _integrity(doc)["skill_md_frontmatter"]["name"] = "pdf"
        text = mcp_skip_reason_text(doc, skill_mcp.REASON_NAME_MISMATCH, include_detail=True)
        assert '"pdf"' in text and '"pdf-tools"' in text


@pytest.mark.unit
class TestManifestAndHelpers:
    def test_manifest_lists_skill_md_first_with_hashes(self):
        manifest = mcp_manifest_from_doc(_doc())
        assert [f.path for f in manifest.files] == ["SKILL.md", "scripts/extract.py"]
        assert manifest.files[1].sha256 == SHA_B
        assert manifest.frontmatter == {"name": "pdf-tools", "description": "Fill PDF forms."}
        assert manifest.path == "/skills/pdf-tools"

    def test_baseline_gaps(self):
        doc = _doc()
        _integrity(doc)["file_hashes"] = [
            {"path": "SKILL.md", "sha256": SHA_A, "size_bytes": 1},
            {"path": "gone.md", "sha256": SHA_A, "size_bytes": 1},
        ]
        assert baseline_gaps(doc) == (["scripts/extract.py"], ["gone.md"])

    def test_problem_text(self):
        assert problem_text(None, None) is None
        assert problem_text("no_frontmatter", None) == "no_frontmatter"
        assert problem_text("frontmatter_ambiguous", "yes") == "frontmatter_ambiguous: yes"

    def test_strip_removes_only_mcp_fields(self):
        payload = {"name": "x", "content_integrity": copy.deepcopy(_integrity(_doc()))}
        strip_mcp_frontmatter(payload)
        assert "skill_md_frontmatter" not in payload["content_integrity"]
        assert "skill_md_frontmatter_problem" not in payload["content_integrity"]
        assert payload["content_integrity"]["file_hashes"]

    def test_strip_tolerates_missing_integrity(self):
        assert strip_mcp_frontmatter({"name": "x"}) == {"name": "x"}
