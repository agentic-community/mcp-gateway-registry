"""
The one SKILL.md frontmatter parser.

Registration (``POST /api/skills/parse-skill-md`` and the stored name,
description, version and tags) and the SKILL.md viewer
(``GET /api/skills/{path}/content``) both read frontmatter through this
module, so the card, the search index and the viewer agree on what a field
says. The frontend does not parse YAML.

Frontmatter is registrant-controlled, so it is read with PyYAML's data-only
``BaseLoader`` behind limits on size and nesting, and documents carrying
aliases, explicit tags or invalid Unicode are rejected outright.
"""

import logging
import re
from typing import Any

import yaml
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Constants
MAX_SKILL_FRONTMATTER_CHARS: int = 64 * 1024
MAX_SKILL_YAML_DEPTH: int = 32
MAX_BODY_DESCRIPTION_CHARS: int = 500
METADATA_STRING_FIELDS: tuple[str, ...] = ("name", "description", "version")

# A leading frontmatter block: an optional BOM, a ``---`` line, the YAML, then a
# closing ``---`` line that may end the file. ``[^\S\n]`` is horizontal
# whitespace, which also absorbs the ``\r`` of CRLF line endings.
_LEADING_BLOCK = re.compile(
    r"\A\ufeff?---[^\S\n]*\n(.*?)^---[^\S\n]*(?:\n|\Z)",
    re.DOTALL | re.MULTILINE,
)
# Fallback metadata locations for registration only: a ```yaml or ```yml fence
# anywhere in the document, optionally wrapping its own ``---`` markers.
_YAML_FENCE_OPEN = re.compile(r"```ya?ml[^\S\n]*\n", re.IGNORECASE)
_YAML_FENCE_CLOSE: str = "\n```"
_FENCE_MARKERS = re.compile(r"^---[^\S\n]*\n|\n---[^\S\n]*$")
_H1_HEADING = re.compile(r"^#\s+(.+)$", re.MULTILINE)


class SkillMdParts(BaseModel):
    """A SKILL.md document split at its leading frontmatter block."""

    frontmatter: str | None = Field(
        None,
        description="Raw YAML between the --- markers, or None when the document has no block",
    )
    body: str = Field(
        ...,
        description="Text after the closing marker, or the whole document when there is no block",
    )


def _is_plain_data(
    source: str,
) -> bool:
    """Check the YAML event stream for anything beyond plain nested data.

    Args:
        source: YAML text to scan.

    Returns:
        False when the stream has an alias, an explicit tag, or nesting deeper
        than ``MAX_SKILL_YAML_DEPTH``; True otherwise.

    Raises:
        yaml.YAMLError: The text is not valid YAML.
        UnicodeEncodeError: A scalar holds a lone surrogate.
    """
    depth = 0
    for event in yaml.parse(source, Loader=yaml.BaseLoader):
        if isinstance(event, yaml.AliasEvent) or getattr(event, "tag", None) is not None:
            return False
        if isinstance(event, yaml.ScalarEvent):
            event.value.encode("utf-8")
        if isinstance(event, yaml.MappingStartEvent | yaml.SequenceStartEvent):
            depth += 1
            if depth > MAX_SKILL_YAML_DEPTH:
                return False
        elif isinstance(event, yaml.MappingEndEvent | yaml.SequenceEndEvent):
            depth -= 1
    return True


def _locate_metadata_block(
    content: str,
) -> tuple[str | None, str]:
    """Find the YAML that registration reads metadata from.

    The leading ``---`` block wins. Otherwise the first ```yaml fence is used,
    with any ``---`` markers inside it removed.

    Args:
        content: The SKILL.md document.

    Returns:
        The YAML text (None when there is none) and the content after it.
    """
    parts = split_skill_md(content)
    if parts.frontmatter is not None:
        return parts.frontmatter, parts.body

    scan = content[: MAX_SKILL_FRONTMATTER_CHARS + 1]
    fence = _YAML_FENCE_OPEN.search(scan)
    if not fence:
        return None, content
    end = scan.find(_YAML_FENCE_CLOSE, fence.end())
    if end == -1:
        return None, content
    block = _FENCE_MARKERS.sub("", scan[fence.end() : end])
    return block, content[end + len(_YAML_FENCE_CLOSE) :]


def _metadata_fields(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Project the registry's metadata fields out of a parsed frontmatter mapping.

    Keys match case-insensitively. String fields are stripped, so a folded
    (``>``) description loses its trailing newline, and a blank one is
    skipped so the document body can supply it.

    Args:
        metadata: Mapping returned by ``load_skill_frontmatter``.

    Returns:
        Any of ``name``, ``description``, ``version`` and ``tags`` that the
        frontmatter sets.
    """
    fields: dict[str, Any] = {}
    for raw_key, value in metadata.items():
        if not isinstance(raw_key, str):
            continue
        key = raw_key.lower()
        if key in METADATA_STRING_FIELDS and isinstance(value, str):
            if value.strip():
                fields[key] = value.strip()
        elif key == "tags":
            if isinstance(value, str):
                value = value.split(",")
            if isinstance(value, list):
                fields["tags"] = [
                    tag.strip() for tag in value if isinstance(tag, str) and tag.strip()
                ]
    return fields


def _first_paragraph(
    content: str,
) -> str | None:
    """Return the first markdown paragraph, skipping headings and fences.

    Args:
        content: Markdown text.

    Returns:
        The paragraph's lines joined by spaces and cut to
        ``MAX_BODY_DESCRIPTION_CHARS``, or None when there is none.
    """
    paragraph_lines: list[str] = []
    for line in content.split("\n"):
        stripped = line.strip()
        is_break = not stripped or stripped.startswith("#") or stripped.startswith("```")
        if is_break:
            if paragraph_lines:
                break
            continue
        paragraph_lines.append(stripped)
    if not paragraph_lines:
        return None
    return " ".join(paragraph_lines)[:MAX_BODY_DESCRIPTION_CHARS]


def _name_slug(
    name: str,
) -> str:
    """Convert a display name such as "My Skill Name" to "my-skill-name"."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower())
    slug = re.sub(r"-+", "-", slug)
    return slug.strip("-")


def load_skill_frontmatter(
    frontmatter: str,
) -> dict[str, Any] | None:
    """Parse frontmatter YAML into plain data.

    Scalars stay strings (``version: 1.10`` is ``"1.10"``), so the result holds
    only strings, lists and nested mappings and is JSON-serializable as is.

    Args:
        frontmatter: YAML text between the frontmatter markers.

    Returns:
        The mapping. An empty or comment-only document yields ``{}``. None
        means the text was rejected: over ``MAX_SKILL_FRONTMATTER_CHARS``,
        invalid YAML, an alias, an explicit tag, invalid Unicode, nesting
        deeper than ``MAX_SKILL_YAML_DEPTH``, or a top level that is not a
        mapping.

    Example:
        >>> load_skill_frontmatter("description: >\\n  first\\n  second")
        {'description': 'first second\\n'}
    """
    if len(frontmatter) > MAX_SKILL_FRONTMATTER_CHARS:
        logger.debug(f"SKILL.md frontmatter rejected: {len(frontmatter)} chars over the limit")
        return None
    source = frontmatter + "\n"
    try:
        if not _is_plain_data(source):
            logger.debug("SKILL.md frontmatter rejected: alias, tag, or nesting limit")
            return None
        # BaseLoader preserves scalar text and cannot construct Python objects.
        metadata = yaml.load(source, Loader=yaml.BaseLoader)  # nosec B506 - data-only loader
    except (yaml.YAMLError, ValueError) as e:
        logger.debug(f"SKILL.md frontmatter rejected: {type(e).__name__}")
        return None
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        logger.debug(f"SKILL.md frontmatter rejected: top level is {type(metadata).__name__}")
        return None
    return metadata


def split_skill_md(
    content: str,
) -> SkillMdParts:
    """Split a SKILL.md document at its leading ``---`` frontmatter block.

    Accepts a leading BOM, CRLF line endings, an empty block, and a closing
    marker at the end of the file. A block that does not close within the
    first ``MAX_SKILL_FRONTMATTER_CHARS`` characters is not a block.

    Args:
        content: The SKILL.md document.

    Returns:
        The raw frontmatter YAML and the body after it.
    """
    match = _LEADING_BLOCK.match(content[: MAX_SKILL_FRONTMATTER_CHARS + 1])
    if not match:
        return SkillMdParts(frontmatter=None, body=content)
    return SkillMdParts(frontmatter=match.group(1), body=content[match.end() :])


def parse_skill_md_for_display(
    content: str,
) -> dict[str, Any]:
    """Prepare a SKILL.md document for the viewer.

    Only a leading ``---`` block is frontmatter here. A ```yaml fence in the
    body is content and stays in the body.

    Args:
        content: The SKILL.md document.

    Returns:
        ``frontmatter``: the parsed mapping, or None when the document has no
        block or ``load_skill_frontmatter`` rejected it. ``frontmatter_raw``:
        the block's YAML as written, or None when there is no block, so a
        rejected block can still be shown. ``body``: the markdown after the
        block, or the whole document when there is no block.
    """
    parts = split_skill_md(content)
    if parts.frontmatter is None:
        return {"frontmatter": None, "frontmatter_raw": None, "body": content}
    return {
        "frontmatter": load_skill_frontmatter(parts.frontmatter),
        "frontmatter_raw": parts.frontmatter,
        "body": parts.body,
    }


def extract_skill_md_metadata(
    content: str,
) -> dict[str, Any]:
    """Extract the registry's skill metadata from a SKILL.md document.

    Frontmatter comes from the leading ``---`` block, else the first ```yaml
    fence. A rejected block contributes nothing but is still removed before
    the fallbacks run: the first H1 heading supplies a missing name and the
    first paragraph a missing description.

    Args:
        content: The SKILL.md document.

    Returns:
        ``name``, ``description`` and ``version`` (each a string or None),
        ``tags`` (a list), and ``name_slug`` when a name was found.
    """
    result: dict[str, Any] = {
        "name": None,
        "description": None,
        "version": None,
        "tags": [],
    }
    block, remainder = _locate_metadata_block(content)
    if block is not None:
        metadata = load_skill_frontmatter(block)
        if metadata:
            result.update(_metadata_fields(metadata))
        content = remainder

    if not result["name"]:
        h1_match = _H1_HEADING.search(content)
        if h1_match:
            result["name"] = h1_match.group(1).strip()

    if not result["description"]:
        result["description"] = _first_paragraph(content)

    if result["name"]:
        result["name_slug"] = _name_slug(result["name"])
    return result
