"""Tests for the shared SKILL.md frontmatter parser (registry.services.skill_frontmatter)."""

from unittest.mock import patch

import httpx
import pytest

from registry.services.skill_frontmatter import (
    extract_skill_md_metadata,
    load_skill_frontmatter,
    parse_skill_md_for_display,
    split_skill_md,
)
from registry.services.skill_service import _parse_skill_md_content

# A folded description whose continuation line has a ": ", plus the nested
# and list values the Agent Skills format allows.
FOLDED_SKILL_MD: str = (
    "---\n"
    "name: example-skill\n"
    "description: >\n"
    "  Summarizes a document.\n"
    '  Use when: the user asks for "a summary".\n'
    "metadata:\n"
    "  author: example-team\n"
    '  version: "1.0"\n'
    "allowed-tools:\n"
    "  - Read\n"
    "  - Grep\n"
    "---\n"
    "# Example Skill\n"
    "\n"
    "Body text.\n"
)
FOLDED_DESCRIPTION: str = 'Summarizes a document. Use when: the user asks for "a summary".'


@pytest.mark.parametrize(
    ("style", "expected"),
    [(" >", "first second\n"), (" |", "first\nsecond\n"), (" |-", "first\nsecond")],
)
def test_multiline_description(style: str, expected: str) -> None:
    assert (
        load_skill_frontmatter(f"description:{style}\n  first\n  second")["description"] == expected
    )


@pytest.mark.parametrize(
    "source",
    [
        r'description: "\uD800"',
        "description: !custom text",
        "name: &x text\ndescription: *x",
        "name: " + "[" * 33 + "]" * 33,
        "name: " + "x" * 65536,
        "name: [unfinished",
        "- just\n- a list",
        "just a scalar",
    ],
)
def test_unsafe_or_non_mapping_frontmatter_is_rejected(source: str) -> None:
    assert load_skill_frontmatter(source) is None


@pytest.mark.parametrize("source", ["", "# only a comment", "   \n"])
def test_empty_frontmatter_is_an_empty_mapping(source: str) -> None:
    assert load_skill_frontmatter(source) == {}


def test_nested_values_stay_plain_strings() -> None:
    result = load_skill_frontmatter("metadata:\n  version: 1.10\n  enabled: true\ntags: [a, 2]")

    assert result == {"metadata": {"version": "1.10", "enabled": "true"}, "tags": ["a", "2"]}


@pytest.mark.parametrize(
    ("document", "frontmatter", "body"),
    [
        ("---\nname: x\n---\nBody\n", "name: x\n", "Body\n"),
        ("\ufeff---\nname: x\n---\nBody\n", "name: x\n", "Body\n"),
        ("---\r\nname: x\r\n---\r\nBody\r\n", "name: x\r\n", "Body\r\n"),
        ("---\nname: x\n---", "name: x\n", ""),
        ("---  \nname: x\n---\t\nBody\n", "name: x\n", "Body\n"),
        ("---\n---\nBody\n", "", "Body\n"),
    ],
    ids=["plain", "bom", "crlf", "closes-at-eof", "trailing-space-markers", "empty-block"],
)
def test_split_finds_leading_block(document: str, frontmatter: str, body: str) -> None:
    parts = split_skill_md(document)

    assert (parts.frontmatter, parts.body) == (frontmatter, body)


@pytest.mark.parametrize(
    "document",
    [
        "# Title\n\n---\nname: x\n---\n",
        "---\nname: x\nno closing marker\n",
        "--- name: x\n---\n",
        "---\nname: x\n----\n",
        "---\n" + "a: b\n" * 20000 + "---\n",
    ],
    ids=["not-at-start", "unclosed", "text-on-opening-line", "four-dashes", "over-size-limit"],
)
def test_split_without_leading_block_keeps_whole_document(document: str) -> None:
    parts = split_skill_md(document)

    assert (parts.frontmatter, parts.body) == (None, document)


def test_display_parses_folded_and_nested_frontmatter() -> None:
    view = parse_skill_md_for_display(FOLDED_SKILL_MD)

    assert view == {
        "frontmatter": {
            "name": "example-skill",
            "description": FOLDED_DESCRIPTION + "\n",
            "metadata": {"author": "example-team", "version": "1.0"},
            "allowed-tools": ["Read", "Grep"],
        },
        "frontmatter_raw": FOLDED_SKILL_MD.split("---\n")[1],
        "body": "# Example Skill\n\nBody text.\n",
    }


def test_display_keeps_rejected_block_as_raw_text() -> None:
    view = parse_skill_md_for_display("---\ndescription: Use when: asked\n---\n# Title\n")

    assert view == {
        "frontmatter": None,
        "frontmatter_raw": "description: Use when: asked\n",
        "body": "# Title\n",
    }


def test_display_leaves_yaml_fence_in_body() -> None:
    document = "# Title\n\n```yaml\nname: example\n```\n"

    view = parse_skill_md_for_display(document)

    assert view == {"frontmatter": None, "frontmatter_raw": None, "body": document}


def test_metadata_matches_what_the_viewer_shows() -> None:
    metadata = extract_skill_md_metadata(FOLDED_SKILL_MD)
    view = parse_skill_md_for_display(FOLDED_SKILL_MD)

    assert metadata["description"] == view["frontmatter"]["description"].strip()


def test_metadata_strips_folded_description() -> None:
    result = extract_skill_md_metadata("---\ndescription: >\n  first\n  second\n---\n")

    assert result["description"] == "first second"


def test_metadata_skips_blank_description_for_body_paragraph() -> None:
    result = extract_skill_md_metadata("---\ndescription: '  '\n---\n\nFrom the body.\n")

    assert result["description"] == "From the body."


def test_metadata_ignores_empty_block_markers() -> None:
    result = extract_skill_md_metadata("---\n---\n# Title\n\nFirst paragraph.\n")

    assert (result["name"], result["description"]) == ("Title", "First paragraph.")


async def _parse_document(document: str) -> dict:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=document))
    with patch(
        "registry.services.skill_service.guarded_async_client",
        return_value=httpx.AsyncClient(transport=transport),
    ):
        return await _parse_skill_md_content("https://8.8.8.8/SKILL.md")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opening", "closing", "tags"),
    [
        ("---\n", "\n---", "[alpha, 'beta, gamma', [], ' ']"),
        ("```YML\n---\n", "\n---\n```", "[alpha, 'beta, gamma']"),
        ("```yaml\n", "\n```", "alpha, beta, , gamma"),
    ],
)
async def test_document_metadata(opening: str, closing: str, tags: str) -> None:
    document = (
        f"{opening}NAME: Sample Skill\nversion: 01\ndescription: |-\n"
        f"  first\n  second\ntags: {tags}{closing}\n\n# Body Title\n\nBody text.\n"
    )

    result = await _parse_document(document)

    assert result["name_slug"] == "sample-skill"
    assert result["description"] == "first\nsecond"
    assert result["version"] == "01"
    assert result["tags"] == (
        ["alpha", "beta", "gamma"] if tags.startswith("alpha") else ["alpha", "beta, gamma"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    ["[name, description]", "name: [unfinished", "name: [nested]\ndescription: {nested: value}"],
)
async def test_invalid_metadata_falls_back_to_body(metadata: str) -> None:
    result = await _parse_document(f"---\n{metadata}\n---\n\n# Body Title\n\nBody text.\n")

    assert (result["name"], result["description"]) == ("Body Title", "Body text.")


@pytest.mark.asyncio
async def test_fetched_document_keeps_url_fields() -> None:
    result = await _parse_document(FOLDED_SKILL_MD)

    assert result["skill_md_url"] == "https://8.8.8.8/SKILL.md"
    assert result["description"] == FOLDED_DESCRIPTION
