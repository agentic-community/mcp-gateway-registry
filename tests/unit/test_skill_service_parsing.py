"""Unit tests for SKILL.md metadata extraction across the supported frontmatter formats.

These run against the production parser. An earlier version of this file
carried its own copy of the line-based parser and tested that copy.
"""

from registry.services.skill_frontmatter import (
    extract_skill_md_metadata,
)


class TestFrontmatterParsing:
    """Tests for SKILL.md frontmatter parsing."""

    def test_standard_frontmatter_at_start(self):
        """Test parsing standard YAML frontmatter at file start."""
        content = """---
name: pdf-tool
description: Extract text from PDF files
version: 1.0.0
tags: pdf, extraction
---

# PDF Tool

This skill handles PDF processing.
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "pdf-tool"
        assert result["description"] == "Extract text from PDF files"
        assert result["version"] == "1.0.0"
        assert result["tags"] == ["pdf", "extraction"]

    def test_yaml_codeblock_with_markers(self):
        """Test parsing YAML in code block with --- markers (React skill format)."""
        content = """# Feature Flags Skill

```yaml
---
name: flags
description: Use when you need to check feature flag states
version: 2.0.0
---
```

## Overview

This skill manages feature flag inspection.
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "flags"
        assert result["description"] == "Use when you need to check feature flag states"
        assert result["version"] == "2.0.0"

    def test_yaml_codeblock_without_markers(self):
        """Test parsing YAML in code block without --- markers."""
        content = """# Simple Skill

```yaml
name: simple-skill
description: A simple skill example
tags: example, demo
```

## Usage

Just use it!
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "simple-skill"
        assert result["description"] == "A simple skill example"
        assert result["tags"] == ["example", "demo"]

    def test_yml_extension_codeblock(self):
        """Test parsing with ```yml instead of ```yaml."""
        content = """# YML Skill

```yml
name: yml-skill
description: Uses yml extension
```

## Details
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "yml-skill"
        assert result["description"] == "Uses yml extension"

    def test_tags_as_yaml_list(self):
        """Test parsing tags as YAML list format."""
        content = """---
name: list-tags
description: Test list tags
tags: [tag1, tag2, tag3]
---
"""
        result = extract_skill_md_metadata(content)
        assert result["tags"] == ["tag1", "tag2", "tag3"]

    def test_tags_with_quotes(self):
        """Test parsing quoted tags in a YAML flow list."""
        content = """---
name: quoted-tags
description: Test quoted tags
tags: ["tag-a", 'tag-b', tag-c]
---
"""
        result = extract_skill_md_metadata(content)
        assert result["tags"] == ["tag-a", "tag-b", "tag-c"]

    def test_quoted_values(self):
        """Test parsing values with quotes."""
        content = """---
name: "quoted-name"
description: 'Single quoted description'
version: "1.2.3"
---
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "quoted-name"
        assert result["description"] == "Single quoted description"
        assert result["version"] == "1.2.3"

    def test_no_frontmatter(self):
        """Test content with no frontmatter falls back to the heading and first paragraph."""
        content = """# Just a Heading

Some content without any frontmatter.
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "Just a Heading"
        assert result["description"] == "Some content without any frontmatter."
        assert result["version"] is None
        assert result["tags"] == []

    def test_standard_frontmatter_priority(self):
        """Test standard frontmatter takes priority over code blocks."""
        content = """---
name: priority-name
description: Priority description
---

# Some Heading

```yaml
name: ignored-name
description: This should be ignored
```
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "priority-name"
        assert result["description"] == "Priority description"

    def test_multiline_description_in_codeblock(self):
        """Test that only first line of description is captured."""
        content = """```yaml
name: multiline-test
description: First line of description
version: 1.0.0
```
"""
        result = extract_skill_md_metadata(content)
        assert result["description"] == "First line of description"

    def test_facebook_react_flags_skill_format(self):
        """Test exact format from facebook/react flags skill."""
        content = """# Feature Flags Skill

```yaml
---
name: flags
description: Use when you need to check feature flag states, compare channels, or debug why a feature behaves differently across release channels.
---
```

## Overview

This skill manages feature flag inspection across multiple release channels.
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "flags"
        assert "feature flag states" in result["description"]
        assert "release channels" in result["description"]

    def test_case_insensitive_yaml_tag(self):
        """Test YAML/yaml/YML/yml all work."""
        formats = [
            "```YAML\nname: test1\n```",
            "```yaml\nname: test2\n```",
            "```YML\nname: test3\n```",
            "```yml\nname: test4\n```",
        ]
        for i, content in enumerate(formats, 1):
            result = extract_skill_md_metadata(content)
            assert result["name"] == f"test{i}", f"Failed for format: {content}"

    def test_empty_content(self):
        """Test empty content returns None values."""
        result = extract_skill_md_metadata("")
        assert result["name"] is None
        assert result["description"] is None

    def test_whitespace_handling(self):
        """Test whitespace in frontmatter is handled correctly."""
        content = """---
name:   spaced-name
description:    Spaced description
---
"""
        result = extract_skill_md_metadata(content)
        assert result["name"] == "spaced-name"
        assert result["description"] == "Spaced description"
