"""Tests for the shared SKILL.md frontmatter parser (registry.services.skill_frontmatter)."""

import logging
from unittest.mock import patch

import httpx
import pytest
import yaml

from registry.services import skill_frontmatter
from registry.services.skill_frontmatter import (
    MAX_SKILL_FRONTMATTER_CHARS,
    MAX_SKILL_MD_DISPLAY_CHARS,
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
FOLDED_BODY: str = "# Example Skill\n\nBody text.\n"
FOLDED_DESCRIPTION: str = 'Summarizes a document. Use when: the user asks for "a summary".'

# Accepted YAML shapes, for checking the single-pass loader against PyYAML's
# BaseLoader, which the registry used before.
BASE_LOADER_PARITY_SOURCES: list[str] = [
    "name: x\ndescription: >\n  a\n  b\n",
    "a: [1, [2, 3], {b: c}]\n",
    "a:\n  - x\n  - {y: z, w: [q]}\n  -\n    k: v\n",
    "a: 'single ''quoted'''\n",
    'b: "tab\\tand \\u00e9"\n',
    "? plain\n: value\n",
    "dup: 1\ndup: 2\n",
    "<<: {a: b}\nc: d\n",
    "empty:\nnull_word: null\ntilde: ~\nbool: yes\n",
    "%YAML 1.1\n---\na: b\n",
    "anchor_only: &x val\n",
    "multi: line\n  continued plain\n",
]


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
        "a: b\n...\nc: d",
        "? [complex, key]\n: value",
        "name: &a one\ndescription: &a two",
    ],
)
def test_unsafe_or_non_mapping_frontmatter_is_rejected(source: str) -> None:
    assert load_skill_frontmatter(source) is None


@pytest.mark.parametrize("source", ["", "# only a comment", "   \n"])
def test_empty_frontmatter_is_an_empty_mapping(source: str) -> None:
    assert load_skill_frontmatter(source) == {}


@pytest.mark.parametrize("source", BASE_LOADER_PARITY_SOURCES)
def test_loader_matches_pyyaml_base_loader(source: str) -> None:
    expected = yaml.load(source, Loader=yaml.BaseLoader)  # nosec B506 - data-only loader

    assert load_skill_frontmatter(source) == expected


def test_nested_values_stay_plain_strings() -> None:
    result = load_skill_frontmatter("metadata:\n  version: 1.10\n  enabled: true\ntags: [a, 2]")

    assert result == {"metadata": {"version": "1.10", "enabled": "true"}, "tags": ["a", "2"]}


def test_loader_returns_independent_copies() -> None:
    first = load_skill_frontmatter("tags: [a, b]\n")
    first["tags"].append("mutated")

    assert load_skill_frontmatter("tags: [a, b]\n") == {"tags": ["a", "b"]}


def test_rejection_log_names_the_error_but_not_the_frontmatter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    skill_frontmatter._parse_frontmatter_json.cache_clear()
    caplog.set_level(logging.DEBUG, logger=skill_frontmatter.__name__)

    load_skill_frontmatter("name: ok\ndescription: private-detail: more\n")

    assert (
        "ScannerError at line 2, column" in caplog.text,
        "private-detail" in caplog.text,
    ) == (True, False)


def test_rejection_log_for_a_duplicate_anchor_omits_the_anchor_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    skill_frontmatter._parse_frontmatter_json.cache_clear()
    caplog.set_level(logging.DEBUG, logger=skill_frontmatter.__name__)

    load_skill_frontmatter("name: &secretanchor one\ndescription: &secretanchor two\n")

    assert (
        "_RejectedFrontmatter at line 2, column" in caplog.text,
        "secretanchor" in caplog.text,
    ) == (True, False)


def test_unchanged_frontmatter_is_parsed_once() -> None:
    skill_frontmatter._parse_frontmatter_json.cache_clear()
    source = "name: cached-skill\ndescription: parsed once\n"

    with patch.object(
        skill_frontmatter,
        "_build_plain_data",
        wraps=skill_frontmatter._build_plain_data,
    ) as build:
        load_skill_frontmatter(source)
        load_skill_frontmatter(source)

    assert build.call_count == 1


@pytest.mark.parametrize(
    ("document", "frontmatter", "body"),
    [
        ("---\nname: x\n---\nBody\n", "name: x\n", "Body\n"),
        ("\ufeff---\nname: x\n---\nBody\n", "name: x\n", "Body\n"),
        ("---\r\nname: x\r\n---\r\nBody\r\n", "name: x\r\n", "Body\r\n"),
        ("---\nname: x\n---", "name: x\n", ""),
        ("---  \nname: x\n---\t\nBody\n", "name: x\n", "Body\n"),
        ("---\n---\nBody\n", "", "Body\n"),
        ("---\nname: x\n---x\n---\nBody\n", "name: x\n---x\n", "Body\n"),
    ],
    ids=[
        "plain",
        "bom",
        "crlf",
        "closes-at-eof",
        "trailing-space-markers",
        "empty-block",
        "skips-marker-with-text",
    ],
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
        "---\nname: x\n---x",
        "---\n" + "a: b\n" * 20000 + "---\n",
    ],
    ids=[
        "not-at-start",
        "unclosed",
        "text-on-opening-line",
        "four-dashes",
        "text-after-marker-at-eof",
        "over-size-limit",
    ],
)
def test_split_without_leading_block_keeps_whole_document(document: str) -> None:
    parts = split_skill_md(document)

    assert (parts.frontmatter, parts.body) == (None, document)


def test_split_checks_the_whole_closing_line_at_the_size_limit() -> None:
    # The candidate "---" ends MAX_SKILL_FRONTMATTER_CHARS + 1 characters into
    # the document and its line goes on past that point, so it does not close.
    yaml_text = "a: b\n" + "#" * (MAX_SKILL_FRONTMATTER_CHARS - 12) + "\n"
    document = "---\n" + yaml_text + "---not-a-marker\nreal: body\n"

    parts = split_skill_md(document)

    assert (parts.frontmatter, parts.body) == (None, document)


def test_split_accepts_a_block_of_exactly_the_size_limit() -> None:
    # Both marker lines count: "---\n" + YAML + "---\n" is exactly the limit.
    yaml_text = "a: b\n" + "#" * (MAX_SKILL_FRONTMATTER_CHARS - 14) + "\n"

    parts = split_skill_md("---\n" + yaml_text + "---\nBody\n")

    assert (parts.frontmatter, parts.body) == (yaml_text, "Body\n")


def test_split_rejects_a_block_one_over_the_size_limit() -> None:
    yaml_text = "a: b\n" + "#" * (MAX_SKILL_FRONTMATTER_CHARS - 13) + "\n"
    document = "---\n" + yaml_text + "---\nBody\n"

    assert split_skill_md(document).frontmatter is None


@pytest.mark.parametrize(
    "document",
    [
        "---" + " " * MAX_SKILL_FRONTMATTER_CHARS + "\nname: x\n---\nBody\n",
        "---\nname: x\n---" + " " * MAX_SKILL_FRONTMATTER_CHARS + "\nBody\n",
        "---\nname: x\n---" + " " * MAX_SKILL_FRONTMATTER_CHARS,
    ],
    ids=["padded-opening-line", "padded-closing-line", "padded-closing-line-at-eof"],
)
def test_padded_marker_lines_cannot_stretch_the_block(document: str) -> None:
    view = parse_skill_md_for_display(document)

    assert view == {"frontmatter": None, "frontmatter_block": None}


@pytest.mark.parametrize(
    ("style", "block_lines", "expected"),
    [
        ("|+", "  one\n  two\n", "one\ntwo\n"),
        ("|+", "  one\n  two\n\n", "one\ntwo\n\n"),
        ("|", "  one\n  two\n\n", "one\ntwo\n"),
        (">+", "  one\n  two\n", "one two\n"),
    ],
)
def test_block_scalar_whitespace_matches_the_block_as_written(
    style: str,
    block_lines: str,
    expected: str,
) -> None:
    parts = split_skill_md(f"---\ndescription: {style}\n{block_lines}---\nBody\n")

    assert load_skill_frontmatter(parts.frontmatter)["description"] == expected


def test_fenced_block_scalar_keeps_its_final_line_break() -> None:
    block, _ = skill_frontmatter._locate_metadata_block("# T\n\n```yaml\nname: |+\n  fenced\n```\n")

    assert load_skill_frontmatter(block) == {"name": "fenced\n"}


def test_display_parses_folded_and_nested_frontmatter() -> None:
    view = parse_skill_md_for_display(FOLDED_SKILL_MD)

    assert view == {
        "frontmatter": {
            "name": "example-skill",
            "description": FOLDED_DESCRIPTION + "\n",
            "metadata": {"author": "example-team", "version": "1.0"},
            "allowed-tools": ["Read", "Grep"],
        },
        "frontmatter_block": FOLDED_SKILL_MD.removesuffix(FOLDED_BODY),
    }


def test_display_block_is_a_prefix_of_the_document() -> None:
    document = "\ufeff---\r\nname: x\r\n---\r\n# Title\r\n"

    block = parse_skill_md_for_display(document)["frontmatter_block"]

    assert (document.startswith(block), document[len(block) :]) == (True, "# Title\r\n")


def test_display_keeps_rejected_block_for_the_viewer() -> None:
    view = parse_skill_md_for_display("---\ndescription: Use when: asked\n---\n# Title\n")

    assert view == {
        "frontmatter": None,
        "frontmatter_block": "---\ndescription: Use when: asked\n---\n",
    }


def test_display_leaves_yaml_fence_in_body() -> None:
    view = parse_skill_md_for_display("# Title\n\n```yaml\nname: example\n```\n")

    assert view == {"frontmatter": None, "frontmatter_block": None}


def test_display_skips_documents_over_the_viewer_limit() -> None:
    document = "---\nname: x\n---\n" + "a" * MAX_SKILL_MD_DISPLAY_CHARS

    assert parse_skill_md_for_display(document) == {}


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
    [
        "[name, description]",
        "name: [unfinished",
        "name: [nested]\ndescription: {nested: value}",
        "name: &a Anchored\ndescription: &a twice",
    ],
)
async def test_invalid_metadata_falls_back_to_body(metadata: str) -> None:
    result = await _parse_document(f"---\n{metadata}\n---\n\n# Body Title\n\nBody text.\n")

    assert (result["name"], result["description"]) == ("Body Title", "Body text.")


@pytest.mark.asyncio
async def test_fetched_document_keeps_url_fields() -> None:
    result = await _parse_document(FOLDED_SKILL_MD)

    assert result["skill_md_url"] == "https://8.8.8.8/SKILL.md"
    assert result["description"] == FOLDED_DESCRIPTION
