"""Tests for parse_frontmatter_for_mcp (MCP Skills extension, issue #1989).

An MCP client compares the listed frontmatter with what it parses from the
served SKILL.md. These tests pin which documents the registry serves, and
that values YAML 1.1 and YAML 1.2 parsers read differently are refused.
"""

import pytest

from registry.services.skill_frontmatter import (
    MCP_PROBLEM_AMBIGUOUS,
    MCP_PROBLEM_NO_FRONTMATTER,
    MCP_PROBLEM_TOO_LARGE,
    MCP_PROBLEM_UNPARSABLE,
    parse_frontmatter_for_mcp,
)


def _doc(
    yaml_text: str,
) -> bytes:
    return f"---\n{yaml_text}\n---\n# Body\n".encode()


@pytest.mark.unit
class TestParseFrontmatterForMcp:
    def test_types_scalars(self):
        result = parse_frontmatter_for_mcp(
            _doc(
                'name: pdf-tools\ndescription: d\nmetadata:\n  version: 1.0\n  beta: "yes"\n  n: 3'
            )
        )
        assert result.problem is None
        assert result.frontmatter == {
            "name": "pdf-tools",
            "description": "d",
            "metadata": {"version": 1.0, "beta": "yes", "n": 3},
        }

    @pytest.mark.parametrize(
        "value",
        ["yes", "No", "on", "OFF", "012", "1_000", "1:30", "1e3", "0b11", "0o17", "2024-01-01"],
    )
    def test_refuses_values_yaml_versions_read_differently(self, value):
        result = parse_frontmatter_for_mcp(_doc(f"name: a\ndescription: d\nx: {value}"))
        assert result.problem == MCP_PROBLEM_AMBIGUOUS
        assert result.detail == value
        assert result.frontmatter is None

    def test_flags_ambiguous_keys_too(self):
        result = parse_frontmatter_for_mcp(_doc("name: a\ndescription: d\nyes: 1"))
        assert result.problem == MCP_PROBLEM_AMBIGUOUS

    @pytest.mark.parametrize(
        "value", ['"yes"', "'012'", "true", "false", "null", "12", "1.5", "-3", "0x1F"]
    )
    def test_accepts_values_both_versions_agree_on(self, value):
        result = parse_frontmatter_for_mcp(_doc(f"name: a\ndescription: d\nx: {value}"))
        assert result.problem is None

    def test_fenced_metadata_is_not_frontmatter(self):
        result = parse_frontmatter_for_mcp(b"# Title\n```yaml\nname: a\ndescription: d\n```\n")
        assert result.problem == MCP_PROBLEM_NO_FRONTMATTER

    def test_empty_block_is_no_frontmatter(self):
        assert parse_frontmatter_for_mcp(b"---\n---\nbody").problem == MCP_PROBLEM_NO_FRONTMATTER

    def test_alias_is_unparsable(self):
        result = parse_frontmatter_for_mcp(_doc("name: &n a\ndescription: *n"))
        assert result.problem == MCP_PROBLEM_UNPARSABLE

    def test_infinity_is_unparsable(self):
        result = parse_frontmatter_for_mcp(_doc("name: a\ndescription: d\nx: .inf"))
        assert result.problem == MCP_PROBLEM_UNPARSABLE

    def test_non_utf8_is_unparsable(self):
        assert (
            parse_frontmatter_for_mcp(b"---\nname: \xff\n---\n").problem == MCP_PROBLEM_UNPARSABLE
        )

    def test_over_mcp_cap_is_too_large(self):
        result = parse_frontmatter_for_mcp(_doc("name: a\ndescription: " + "x" * 9000))
        assert result.problem == MCP_PROBLEM_TOO_LARGE

    def test_crlf_and_bom_accepted(self):
        result = parse_frontmatter_for_mcp(
            b"\xef\xbb\xbf---\r\nname: a\r\ndescription: d\r\n---\r\nbody"
        )
        assert result.frontmatter == {"name": "a", "description": "d"}
