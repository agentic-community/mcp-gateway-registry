"""
The one SKILL.md frontmatter parser.

Registration (``POST /api/skills/parse-skill-md`` and the stored name,
description, version and tags) and the SKILL.md viewer
(``GET /api/skills/{path}/content?include_frontmatter=true``) both read
frontmatter through this module, so the card, the search index and the viewer
agree on what a field says. The frontend does not parse YAML.

Frontmatter is registrant-controlled, so it is read in one pass over PyYAML's
event stream into plain strings, lists and mappings, behind limits on size and
nesting. Aliases, explicit tags, invalid Unicode and multiple documents are
rejected outright. Results are cached by frontmatter text, so viewing an
unchanged skill again does not reparse it.
"""

import json
import logging
import re
from functools import lru_cache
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
# Documents larger than this get no viewer fields; the viewer renders
# ``content`` whole. Matches the companion resource cap in skill_routes.
MAX_SKILL_MD_DISPLAY_CHARS: int = 512 * 1024
# Parsed frontmatter kept per process. Each entry holds at most
# MAX_SKILL_FRONTMATTER_CHARS of source plus its JSON form.
FRONTMATTER_CACHE_SIZE: int = 64
MAX_BODY_DESCRIPTION_CHARS: int = 500
METADATA_STRING_FIELDS: tuple[str, ...] = ("name", "description", "version")

# The opening line of a leading block: an optional BOM, then ``---`` and
# horizontal whitespace only. ``[^\S\n]`` also absorbs the ``\r`` of CRLF.
_BLOCK_OPEN = re.compile(r"\ufeff?---[^\S\n]*\n")
_BLOCK_CLOSE: str = "\n---"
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


class _RejectedFrontmatter(ValueError):
    """The frontmatter is valid YAML but holds more than plain data."""


def _attach(
    stack: list[list[Any]],
    node: Any,
) -> None:
    """Attach a parsed node to the container on top of a non-empty stack.

    Each stack entry is ``[container, pending_key]``. In a mapping, nodes
    alternate between key and value, and a key must be a scalar.

    Args:
        stack: Containers being built, innermost last.
        node: The scalar string, list or dict just parsed.

    Raises:
        _RejectedFrontmatter: A mapping key is a list or mapping.
    """
    entry = stack[-1]
    container = entry[0]
    if isinstance(container, list):
        container.append(node)
    elif entry[1] is None:
        if not isinstance(node, str):
            raise _RejectedFrontmatter("mapping key is not a scalar")
        entry[1] = node
    else:
        container[entry[1]] = node
        entry[1] = None


def _build_plain_data(
    source: str,
) -> Any:
    """Parse YAML into strings, lists and dicts in one pass over its events.

    Scalars keep their text exactly as PyYAML's ``BaseLoader`` would
    (``version: 1.10`` stays ``"1.10"``), and a repeated key keeps its last
    value, as it does there.

    Args:
        source: YAML text.

    Returns:
        The document's root value, or None for an empty document.

    Raises:
        yaml.YAMLError: The text is not valid YAML.
        _RejectedFrontmatter: The stream has an alias, an explicit tag, a
            non-scalar key, more than one document, or nesting deeper than
            ``MAX_SKILL_YAML_DEPTH``.
        UnicodeEncodeError: A scalar holds a lone surrogate.
    """
    stack: list[list[Any]] = []
    root: Any = None
    documents = 0
    for event in yaml.parse(source, Loader=yaml.BaseLoader):
        if isinstance(event, yaml.AliasEvent):
            raise _RejectedFrontmatter("alias")
        if getattr(event, "tag", None) is not None:
            raise _RejectedFrontmatter("explicit tag")
        if isinstance(event, yaml.DocumentStartEvent):
            documents += 1
            if documents > 1:
                raise _RejectedFrontmatter("more than one document")
        elif isinstance(event, yaml.ScalarEvent):
            event.value.encode("utf-8")
            if stack:
                _attach(stack, event.value)
            else:
                root = event.value
        elif isinstance(event, yaml.MappingStartEvent | yaml.SequenceStartEvent):
            if len(stack) >= MAX_SKILL_YAML_DEPTH:
                raise _RejectedFrontmatter("nesting limit")
            container: dict[str, Any] | list[Any] = (
                {} if isinstance(event, yaml.MappingStartEvent) else []
            )
            if stack:
                _attach(stack, container)
            else:
                root = container
            stack.append([container, None])
        elif isinstance(event, yaml.MappingEndEvent | yaml.SequenceEndEvent):
            stack.pop()
    return root if documents else None


@lru_cache(maxsize=FRONTMATTER_CACHE_SIZE)
def _parse_frontmatter_json(
    source: str,
) -> str:
    """Parse frontmatter once per distinct text and keep the result as JSON.

    Caching the JSON form, not the objects, means every caller decodes its own
    copy and none can alter what the next caller gets.

    Args:
        source: YAML text, already within ``MAX_SKILL_FRONTMATTER_CHARS``.

    Returns:
        The mapping as JSON, ``"{}"`` for an empty document, or ``"null"``
        when the text is rejected.
    """
    try:
        data = _build_plain_data(source)
    except (yaml.YAMLError, ValueError) as e:
        logger.debug(f"SKILL.md frontmatter rejected: {type(e).__name__}: {e}")
        return "null"
    if data is None:
        return "{}"
    if not isinstance(data, dict):
        logger.debug(f"SKILL.md frontmatter rejected: top level is {type(data).__name__}")
        return "null"
    return json.dumps(data)


def _is_marker_line_rest(
    text: str,
) -> bool:
    """True when the rest of a ``---`` line is empty or horizontal whitespace."""
    return not text or text.isspace()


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
    Each call returns a fresh copy, so the caller may modify it.

    Args:
        frontmatter: YAML text between the frontmatter markers.

    Returns:
        The mapping. An empty or comment-only document yields ``{}``. None
        means the text was rejected: over ``MAX_SKILL_FRONTMATTER_CHARS``,
        invalid YAML, an alias, an explicit tag, a non-scalar key, invalid
        Unicode, more than one document, nesting deeper than
        ``MAX_SKILL_YAML_DEPTH``, or a top level that is not a mapping.

    Example:
        >>> load_skill_frontmatter("description: >\\n  first\\n  second")
        {'description': 'first second\\n'}
    """
    if len(frontmatter) > MAX_SKILL_FRONTMATTER_CHARS:
        logger.debug(f"SKILL.md frontmatter rejected: {len(frontmatter)} chars over the limit")
        return None
    # A fenced block ends without its final line break; restore it so block
    # scalars read the same as in a leading block, which keeps its own.
    source = frontmatter if frontmatter.endswith("\n") else frontmatter + "\n"
    return json.loads(_parse_frontmatter_json(source))


def split_skill_md(
    content: str,
) -> SkillMdParts:
    """Split a SKILL.md document at its leading ``---`` frontmatter block.

    Accepts a leading BOM, CRLF line endings, an empty block, and a closing
    marker at the end of the file. The closing line must hold only ``---``
    and horizontal whitespace up to its line break or the real end of the
    document. A block whose YAML is longer than
    ``MAX_SKILL_FRONTMATTER_CHARS`` is not a block.

    Args:
        content: The SKILL.md document.

    Returns:
        The raw frontmatter YAML and the body after it.
    """
    opening = _BLOCK_OPEN.match(content)
    if not opening:
        return SkillMdParts(frontmatter=None, body=content)
    start = opening.end()
    # Search from the opening line's own line break, so an empty block closes.
    search_from = start - 1
    while True:
        marker = content.find(_BLOCK_CLOSE, search_from)
        line_start = marker + 1
        if marker == -1 or line_start - start > MAX_SKILL_FRONTMATTER_CHARS:
            return SkillMdParts(frontmatter=None, body=content)
        line_break = content.find("\n", line_start)
        line_end = len(content) if line_break == -1 else line_break
        if _is_marker_line_rest(content[line_start + len("---") : line_end]):
            body_start = line_end if line_break == -1 else line_break + 1
            return SkillMdParts(frontmatter=content[start:line_start], body=content[body_start:])
        search_from = line_start


def parse_skill_md_for_display(
    content: str,
) -> dict[str, Any]:
    """Prepare a SKILL.md document for the viewer.

    Only a leading ``---`` block is frontmatter here. A ```yaml fence in the
    body is content and stays in the body. The added response size is bounded
    by the block, never by the document: the viewer takes the body from
    ``content`` itself.

    Args:
        content: The SKILL.md document.

    Returns:
        An empty dict when the document is over ``MAX_SKILL_MD_DISPLAY_CHARS``.
        Otherwise ``frontmatter``, the parsed mapping or None when there is no
        block or it was rejected, and ``frontmatter_block``, the block exactly
        as ``content`` starts with it (both marker lines included) or None when
        there is no block. The body is ``content[len(frontmatter_block):]``.
    """
    if len(content) > MAX_SKILL_MD_DISPLAY_CHARS:
        logger.debug(f"SKILL.md of {len(content)} chars is over the viewer limit")
        return {}
    parts = split_skill_md(content)
    if parts.frontmatter is None:
        return {"frontmatter": None, "frontmatter_block": None}
    return {
        "frontmatter": load_skill_frontmatter(parts.frontmatter),
        "frontmatter_block": content[: len(content) - len(parts.body)],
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
