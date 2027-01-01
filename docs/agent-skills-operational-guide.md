# Agent Skills Operational Guide

## Demo Video

https://github.com/user-attachments/assets/5d1f227a-25f8-480d-9ff9-acba2498844b

---

This guide covers registering, managing, and using Agent Skills in MCP Gateway Registry.

## Overview

Agent Skills are reusable instruction sets that enhance AI coding assistants with specialized workflows and behaviors. Skills are defined in SKILL.md files hosted on GitHub, GitLab, or Bitbucket, and registered in the MCP Gateway Registry for discovery and access control.

## Quick Start

### Prerequisites

- MCP Gateway Registry instance running
- Authenticated user account
- SKILL.md file hosted on GitHub, GitLab, or Bitbucket

### Step 1: Create a SKILL.md File

Create a SKILL.md file in your repository following the [agentskills.io](https://agentskills.io) specification:

```markdown
---
name: pdf-processing
description: Convert and manipulate PDF documents using various tools
---

# PDF Processing Skill

This skill helps you work with PDF documents including conversion, extraction, and manipulation.

## When to Use This Skill

- Converting documents to PDF format
- Extracting text or images from PDFs
- Merging or splitting PDF files
- Adding watermarks or annotations

## Workflow

1. Identify the PDF operation needed
2. Check for required tools (pdftk, poppler-utils)
3. Execute the appropriate command
4. Verify the output

## Examples

### Convert HTML to PDF
```bash
wkhtmltopdf input.html output.pdf
```

### Extract text from PDF
```bash
pdftotext document.pdf output.txt
```
```

With `SKILL_FRONTMATTER_VALIDATION_ENABLED=true` (off by default), the registry checks this frontmatter when you register a skill and when an update changes the SKILL.md URL. A failed check returns HTTP 400 with the reasons:

- `name` must equal the name of the folder that holds SKILL.md. For `.../skills/pdf-processing/SKILL.md` the name is `pdf-processing`, and the match is exact, including case. A SKILL.md at the root of its repository has no folder, so the name is not compared there.
- `name` must also equal the name the skill is registered under.
- `description` must not be empty.
- The frontmatter must be one the [MCP Skills extension](skills-over-mcp.md) can list: no unquoted value that YAML versions read differently (such as `yes` or `off`), no more than 8 KB, and `metadata` a mapping if present.
- The file must start with a `---` frontmatter block of plain YAML. The registry reads `name` and `description` from that block only, not from a heading or the first paragraph.

With the setting off, none of these checks run. The skill registers, and the extension leaves out a skill whose frontmatter fails them. See [Skill is missing from the MCP Skills list](#skill-is-missing-from-the-mcp-skills-list).

Whether the setting is on or off, if the request sets no `version` the registry stores the frontmatter `version`, or `metadata.version` when there is no top-level one. A `version` in the request takes precedence, and the registry logs a warning when the two differ. On update, the frontmatter version is stored only when neither the update nor the skill already has a version. A frontmatter version longer than 32 characters is refused with the setting on and ignored with it off.

Skills registered before the setting was turned on are not revalidated.

### Step 2: Register the Skill

**Using the UI:**

1. Navigate to the Skills section in the dashboard
2. Click "Register Skill"
3. Enter the SKILL.md URL (e.g., `https://github.com/org/repo/blob/main/skills/pdf-processing/SKILL.md`)
4. Fill in additional details:
   - Name: Auto-populated from SKILL.md or enter manually
   - Description: Brief description of the skill
   - Visibility: Public, Private, or Group
   - Tags: Add relevant tags for discovery
5. Click "Register"

**Using the API:**

For API details, see the OpenAPI specification at [api/openapi.json](../api/openapi.json). Use the `registry_management.py` CLI for Python-based commands (see [CLI Commands](#cli-commands) section below).

### Step 3: Verify Registration

Check that the skill is registered and healthy using the CLI:

```bash
# Get skill details
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-get --path pdf-processing

# Check skill health
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-health --path pdf-processing
```

## Managing Skills

### List All Skills

**UI:** Navigate to the Skills section in the dashboard.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-list
```

For custom curl commands with query parameters (e.g., `include_disabled`, `tag`), see [api/openapi.json](../api/openapi.json).

### Update a Skill

**UI:** Click the edit (pencil) icon on a skill card.

A skill cannot be renamed. An update with a different `name` returns HTTP 400. To rename a skill, delete it and register it again. An update that collides with another skill's name or id returns HTTP 409.

If an update changes the SKILL.md URL, the registry fetches the new SKILL.md and its companion files before it saves, and rebuilds the content hashes it uses for drift detection. If the new SKILL.md cannot be fetched, the update fails with HTTP 400 and the skill keeps its previous source. With frontmatter validation on, the new SKILL.md must pass the same checks as a registration (see Step 1), or the update fails with HTTP 400. If the new URL is on a different host, the stored credential is cleared unless the same request sends one, so a token given for one host never goes to another.

An update that leaves the URL unchanged fetches nothing, unless it sets `accept_new_content` (below).

To pin a skill to an exact revision, use a GitHub permalink with the full 40-character commit SHA, for example `https://github.com/org/repo/blob/<commit-sha>/skills/pdf-processing/SKILL.md`, or the matching `raw.githubusercontent.com/org/repo/<commit-sha>/...` URL. To move the skill to a newer revision, update the URL to the new commit SHA. A branch URL such as `.../blob/main/...` tracks the branch: pushing to it changes the content without changing the URL, so drift detection flags the change and disables the skill.

#### Accept new content at the same URL

When a skill registered from a branch has drifted, accept the content that is at the source now.

**UI:** open the skill. Its content view says the content changed at the source and shows an **Accept new content** button to users who can edit the skill. Choose it, then **Check again** after a few seconds to see the content once its scan passes.

**API:** send the update with `accept_new_content: true`:

```bash
curl -X PUT "$REGISTRY_URL/api/skills/pdf-processing" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "pdf-processing",
    "description": "Extract text and tables from PDF files",
    "skill_md_url": "https://github.com/org/repo/blob/main/skills/pdf-processing/SKILL.md",
    "accept_new_content": true
  }'
```

The registry then:

1. Fetches SKILL.md and every companion file once, and records their hashes as the new baseline. The drift flags and the `content-drifted` tag are cleared.
2. Withholds the content while it runs the security scan on exactly those bytes, every file included. Reads return HTTP 409 until the scan finishes, usually within seconds.
3. Releases the content when the scan passes. If drift had disabled the skill, the skill is enabled again, but only when the caller may toggle it (the `toggle_skill` permission). A skill that someone disabled for another reason stays disabled.
4. Keeps the content withheld if the scan fails, and tags the skill `security-pending`. Fix the content at the source and accept again.

If an admin judges a failed scan's findings to be false positives, they can release that content anyway: in the UI with **Release after review** in the skill's content view, or with `POST /api/skills/{path}/release-reviewed` and a body of `{"reason": "..."}` (10 to 500 characters). The registry serves the content with scan state `reviewed`, clears `security-pending`, enables the skill, and stores the admin, the time and the reason on the baseline and in the audit log. The release covers only the content that was scanned: accepting new content, a URL change or a rescan replaces it, and the new content needs its own scan.

The response is the skill as saved, before the scan. Poll `GET /api/skills/{path}` for `is_enabled`, or `GET /api/skills/{path}/security-scan` for the result.

| Situation | Response |
|-----------|----------|
| The source cannot be fetched | 400, nothing saved |
| The skill has more than 512 files, more than 16 MiB in total, or one file over 5 MiB | 400, nothing saved |
| Frontmatter validation is on and the new SKILL.md fails it | 400, nothing saved |
| The skill's SKILL.md is stored in the registry (federated skills) | 400, there is no source to fetch |
| A scan of an earlier accept has not finished | 409, try again when it finishes (a scan that never finished can be retried after 15 minutes) |
| `SKILL_UPDATE_REFETCH_ENABLED=false` | 400, accepting new content is turned off |

The `content-drifted` and `security-pending` tags are managed by the registry: an update cannot remove them by leaving them out of `tags`.

#### What a reader is served

Every content read (`GET /api/skills/{path}/content`, the AI Registry tools' skill tools, and the MCP Skills extension) gets the bytes only when all of these hold:

- The skill has not drifted.
- Its content is not waiting for a scan, and did not fail one.
- The skill is enabled. Its owner and admins can still read a disabled skill.
- The bytes fetched for this read match the baseline hash of that file. A mismatch is recorded as drift, disables the skill, and returns 409 without the bytes.
- The file has a hash in the baseline. A manifest file without one returns 409; run `POST /api/skills/{path}/refresh-resources` or accept new content.

Skills registered before content baselines existed have no hashes and are served as before; register them again or run the baseline backfill described in [Serving Skills to MCP Apps](skills-over-mcp.md).

**API:** For update endpoints, see the OpenAPI specification at [api/openapi.json](../api/openapi.json).

### Enable/Disable Skills

**UI:** Use the toggle switch on the skill card.

**CLI:**
```bash
# Disable a skill
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-toggle --path pdf-processing --enabled false

# Enable a skill
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-toggle --path pdf-processing --enabled true
```

### Delete a Skill

**UI:** Click the delete (trash) icon on a skill card.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-delete --path pdf-processing
```

## Health Monitoring

### Check Skill Health

The registry verifies that SKILL.md files are accessible:

**UI:** Click the refresh icon on a skill card to check health.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-health --path pdf-processing
```

Response example:
```json
{
  "healthy": true,
  "status_code": 200,
  "checked_at": "2025-02-07T15:30:00Z"
}
```

### Health Status Indicators

| Status | Meaning |
|--------|---------|
| Healthy (green) | SKILL.md is accessible |
| Unhealthy (red) | SKILL.md was gone (404 or 410) or blocked by the SSRF guard at the last check |
| Unknown (yellow) | Not yet checked |

The registry records health in two places. Neither stores a failure that may pass on its own. The health check above sends a HEAD request to the SKILL.md URL, and retries with a GET when the server answers HEAD with 405 or 501. It always returns what it saw. It stores the skill as healthy when SKILL.md is reachable and as unhealthy when the URL answers 404 or 410 or the SSRF guard blocks it. A rate limit, server error or timeout is reported but leaves the stored status unchanged, because any user who can view the skill can run the check and could otherwise hide it from agents by repeating the check until the source rate-limits the registry.

The content endpoint (`GET /api/skills/{path}/content`, which the `get_skill_content` MCP tool calls) also records what its own SKILL.md read saw. A successful read marks an unhealthy or unknown skill healthy, and a 404 or 410 marks it unhealthy; it writes only when the status changes. A failed read of a companion resource file does not change health.

Skills with inline SKILL.md content, such as those federated from AgentCore, are healthy without a network request, because the registry serves their content from its database. They report `unknown` until the first health check or content read, which marks them healthy. Earlier releases probed these skills over HTTP and could store `unhealthy` for them; on startup the registry resets any such value to `unknown`.

Semantic search (`POST /api/search/semantic`, and the `search_registry` MCP tool built on it) and `GET /api/skills` both return `health_status` and `last_checked_time` for each skill, read from the same record the UI shows. Clients that pick skills automatically can skip entries whose `health_status` is `unhealthy`. `unknown` means nobody has checked or read the skill yet, which is not a failure.

## Rating Skills

### Submit a Rating

**UI:** Click the star rating widget on a skill card.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-rate --path pdf-processing --rating 5
```

### View Ratings

**UI:** Rating is displayed on the skill card.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-rating --path pdf-processing
```

Response example:
```json
{
  "num_stars": 4.5,
  "rating_details": [
    {"user": "alice", "owner_id": "6f1c2b9e-0d7e-4f5a-9a51-2c1e3f7d8b10", "owner_provider": "keycloak", "rating": 5},
    {"user": "bob", "rating": 4}
  ]
}
```

Each user has one rating per skill, and rating again changes it. The registry finds a user's rating by their account id (`owner_id`). A rating saved before account ids were recorded, such as bob's above, has no `owner_id`, and `OWNERSHIP_ID_MATCH_MODE` decides whether bob can still change it. See [Asset ownership](asset-ownership.md#ratings).

## Serving Skills to MCP Apps

The AI Registry tools server can list skills to apps that support the MCP Skills extension (SEP-2640), such as Claude Code, so the model sees relevant skills without searching. See [Skills over MCP](skills-over-mcp.md) for how to turn it on and which apps work.

## Viewing Skill Content

### View SKILL.md Content

**UI:** Click the info (i) icon on a skill card to open the content modal.

The modal displays:
- YAML frontmatter in a table format
- Formatted markdown content
- Links to GitHub source
- Copy and download buttons

The registry reads the frontmatter with the same YAML parser it uses at registration, and the modal renders what it
returns. Folded (`>`) and literal (`|`) descriptions show their text with the whitespace YAML gives them, lists show one
item per line, and nested maps such as `metadata` show as a nested table. If the registry cannot parse the frontmatter (
for example, it is not valid YAML), the modal shows it as written above the markdown.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-content --path pdf-processing
```

API response example (`GET /api/skills/{path}/content?include_frontmatter=true`):
```json
{
  "content": "---\nname: pdf-processing\ndescription: >\n  Extract text\n  from PDFs.\n---\n# PDF Processing\n...",
  "url": "https://raw.githubusercontent.com/org/repo/main/skills/pdf-processing/SKILL.md",
  "frontmatter": {"name": "pdf-processing", "description": "Extract text from PDFs.\n"},
  "frontmatter_block": "---\nname: pdf-processing\ndescription: >\n  Extract text\n  from PDFs.\n---\n"
}
```

`content` is always the whole file, unchanged. The `frontmatter` and `frontmatter_block` fields appear only with `include_frontmatter=true`, which the UI sends. `frontmatter` is the parsed leading `---` block, or `null` when the file has none or the registry cannot parse it. `frontmatter_block` is that block exactly as `content` starts with it, marker lines included, or `null` when there is no block, so the markdown body is the rest of `content`. Both fields are left out for a file longer than 524,288 characters, and companion resource responses (`?resource=`) never carry them.

### Fetch Companion Resources

A skill's `resource_manifest` lists its companion files under `references`, `scripts`, `agents` and `assets`. Files in every subdirectory are listed, at any depth. The nearest enclosing directory with one of those four names sets the type; a file outside them, such as `phases/plan.md` or `templates/report.html`, is typed by its extension. A nested skill's `SKILL.md` is listed like any other file. The registry leaves out hidden files and directories, `__pycache__`, `__MACOSX` and `node_modules`, and at the top level of the skill also `README.md`, `LICENSE` and files without an extension.

A skill can have at most 512 files, `SKILL.md` included. Registering, updating the source of, or refreshing a larger one fails with HTTP 400 and names the limit. A skill registered by an earlier version keeps its stored file list until you call `POST /api/skills/{path}/refresh-resources`.

Fetch one by passing its manifest path as `resource`:

```bash
curl -H "Authorization: Bearer <token>" \
  "https://your-registry.com/api/skills/pdf-processing/content?resource=assets/report-template.md"
```

The response is always JSON. Text files, including text assets such as templates and schemas, come back in `content`:

```json
{
  "content": "# Report\n\nSummary: {{summary}}\n",
  "size_bytes": 31,
  "path": "assets/report-template.md",
  "type": "asset",
  "url": "https://raw.githubusercontent.com/org/repo/main/skills/pdf-processing/assets/report-template.md"
}
```

An asset that is not UTF-8 text (an image, a font, or a file containing NUL bytes) comes back as base64 in `content_base64`, with `"encoding": "base64"` and no `content` field. The registry decides from the file's bytes, so the same path can switch shape if the upstream file is re-saved in another encoding. Branch on `encoding`, not on the path:

```bash
curl -s -H "Authorization: Bearer <token>" \
  "https://your-registry.com/api/skills/pdf-processing/content?resource=assets/logo.png" \
  | jq -r '.content_base64' | base64 --decode > logo.png
```

References, scripts and agents always come back in `content`, with any invalid UTF-8 bytes replaced by U+FFFD. The mcpgw `get_skill_content` tool returns text the same way, and for a base64 asset returns only its metadata unless the caller passes `include_binary=True`. For any companion resource, text or binary, the tool also returns a `content_type` guessed from the path. A text resource with an unknown extension defaults to `text/plain`, and a binary one to `application/octet-stream`.

`size_bytes` is the byte length of the file as fetched from its host. For a text resource whose invalid bytes were replaced, it can differ from the UTF-8 length of `content`.

`content` is the registrant's text as written, so it can contain control characters such as ANSI escape sequences. Escape or strip them before printing `content` to a terminal.

## Tool Validation

Skills can reference required MCP server tools. Validate tool availability:

**UI:** Click the wrench icon on a skill card.

**API:** For tool validation endpoints, see [api/openapi.json](../api/openapi.json).

Response example:
```json
{
  "all_available": true,
  "tool_results": [
    {
      "tool_name": "Bash",
      "server_path": "/servers/claude-tools",
      "available": true
    }
  ],
  "missing_tools": []
}
```

## Access Control

### Visibility Levels

| Level | Description |
|-------|-------------|
| Public | Visible to all authenticated users |
| Private | Visible only to the owner |
| Group | Visible to specified groups |

Every `/api/skills/{path}` route open to non-admins answers 404 for a skill the caller cannot read, with the same body as a skill that does not exist. A caller who can see a skill but not change it still gets 403 from its write routes (update, delete, toggle, upstream headers and resource refresh).

### Set Visibility

For visibility update endpoints, see [api/openapi.json](../api/openapi.json). Visibility options are:
- `public` - Visible to all authenticated users
- `private` - Visible only to the owner
- `group` - Visible to specified groups (requires `allowed_groups` parameter)

## Search and Discovery

### Search Skills

**UI:** Use the search bar in the Skills section.

**CLI:**
```bash
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-search --query "pdf"
```

For advanced search with multiple filters, see [api/openapi.json](../api/openapi.json).

## Integration with AI Assistants

### Claude Code Integration

Skills in Claude Code are stored as SKILL.md files in skill directories. To use a skill from the registry:

1. **Download the skill content** to your local skills directory:

```bash
# Global skills directory
mkdir -p ~/.claude/skills/pdf-processing
curl -H "Authorization: Bearer <token>" \
  https://your-registry.com/api/skills/pdf-processing/content \
  | jq -r '.content' > ~/.claude/skills/pdf-processing/SKILL.md

# Or project-level skills
mkdir -p .claude/skills/pdf-processing
curl -H "Authorization: Bearer <token>" \
  https://your-registry.com/api/skills/pdf-processing/content \
  | jq -r '.content' > .claude/skills/pdf-processing/SKILL.md
```

2. **Invoke the skill** using the slash command (folder name becomes the command):

```
/pdf-processing
```

See [Claude Code Skills Documentation](https://code.claude.com/docs/en/skills) for more details.

### Cursor Integration

Cursor uses Agent Skills stored in `.agents/skills/` directories. To use a skill from the registry:

1. **Download the skill content** to your project's skills directory:

```bash
mkdir -p .agents/skills/pdf-processing
curl -H "Authorization: Bearer <token>" \
  https://your-registry.com/api/skills/pdf-processing/content \
  | jq -r '.content' > .agents/skills/pdf-processing/SKILL.md
```

2. **Regenerate AGENTS.md** if using custom rules (required after adding new skills)

See [Cursor Agent Skills Documentation](https://cursor.com/docs/context/skills) for more details.

## Troubleshooting

### Skill Registration Fails

1. **Invalid URL**: Ensure the URL points to a valid SKILL.md file
2. **Name conflict**: Skill names must be unique
3. **Invalid name format**: Names must be lowercase alphanumeric with hyphens
4. **Frontmatter rejected (HTTP 400)**: Only with `SKILL_FRONTMATTER_VALIDATION_ENABLED=true`. The response lists each failed check. See [Step 1](#step-1-create-a-skillmd-file)

### Skill is missing from the MCP Skills list

With frontmatter validation off, a skill whose SKILL.md frontmatter has the wrong name or an unservable value registers normally but does not appear in `skills/list`. Ask the registry why:

```bash
uv run python api/registry_management.py skill-mcp-status --path pdf-processing
```

| Reason | Cause | Fix |
|--------|-------|-----|
| `name_mismatch` | The frontmatter `name` differs from the registry name | Make them equal, then update the skill |
| `frontmatter_ambiguous` | An unquoted value such as `yes`, `off` or `1.10` that YAML versions read differently | Quote the value |
| `frontmatter_too_large` | Frontmatter over 8 KB | Move detail into the body |
| `frontmatter_invalid` | A field breaks the Agent Skills format, for example `metadata` is not a mapping | Fix the field |
| `frontmatter_unparsable`, `no_frontmatter` | Invalid YAML, an alias or tag, or no leading `---` block | Fix the block |

To list every skipped skill with its reason, run `skill-mcp-manifests --show-skipped`. A fix in SKILL.md takes effect after you re-register the skill or update it with a changed SKILL.md URL, which rebuilds the baseline. See [Skills over MCP](skills-over-mcp.md#why-a-skill-is-left-out) for the other reasons.

### Skill Shows as Unhealthy

1. **Check URL**: Verify the SKILL.md file is accessible in a browser
2. **Repository access**: Ensure the repository is public or accessible
3. **Raw URL**: The registry uses raw URLs; verify raw content is accessible
4. **Recheck**: After fixing the URL, run the health check or fetch the skill's content once; either one clears the unhealthy status

### Rating Not Saved

1. **Authentication**: Ensure you're authenticated
2. **Valid range**: Ratings must be between 1 and 5
3. **Refresh**: Try refreshing the page after rating

### Content Not Loading

1. **CORS**: The registry proxies content to avoid CORS issues
2. **Health check**: Verify the skill is healthy first
3. **Network**: Check network connectivity to the source
4. **HTTP 409**: The content is withheld. The message says why: it drifted (accept the new content), it is waiting for its security scan (wait), it failed the scan (fix it at the source and accept again), or a file has no baseline hash (refresh the skill's resources). See [What a reader is served](#what-a-reader-is-served).
5. **HTTP 403 "This skill is disabled"**: Only the owner and admins can read a disabled skill's content.

## Best Practices

### Skill Naming

- Use lowercase letters and hyphens only
- Choose descriptive, specific names
- Avoid generic names like "helper" or "utils"

### SKILL.md Content

- Include clear trigger conditions
- Provide step-by-step workflows
- Add practical examples
- Document required tools

### Tagging

- Use consistent tag conventions
- Include category tags (e.g., "documents", "automation")
- Add technology tags (e.g., "pdf", "python")

### Visibility

- Start with private for testing
- Use group visibility for team-specific skills
- Make public for community sharing

## CLI Commands

The `registry_management.py` CLI provides commands for managing skills from the command line.

### Common Parameters

Global parameters must come **before** the subcommand:

| Parameter | Description |
|-----------|-------------|
| `--registry-url` | Registry base URL. Wins over `REGISTRY_URL`; with neither set, `http://localhost` |
| `--token-file` | Path to JSON file containing access token |

### Register Skills from Anthropic Skills Repository

Register coding, documentation, and spreadsheet skills from the official [anthropics/skills](https://github.com/anthropics/skills) repository:

```bash
# Set common variables
REGISTRY_URL="https://your-registry.com"
TOKEN_FILE="/path/to/.token"

# Register doc-coauthoring skill (collaborative documentation)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-register \
  --name doc-coauthoring \
  --url "https://github.com/anthropics/skills/blob/main/skills/doc-coauthoring/SKILL.md" \
  --description "Guide users through structured workflow for co-authoring documentation" \
  --tags docs,authoring,collaboration \
  --visibility public

# Register docx skill (Word document handling)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-register \
  --name docx \
  --url "https://github.com/anthropics/skills/blob/main/skills/docx/SKILL.md" \
  --description "Create and manipulate Microsoft Word documents" \
  --tags docs,word,docx,documents \
  --visibility public

# Register xlsx skill (Excel spreadsheet handling)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-register \
  --name xlsx \
  --url "https://github.com/anthropics/skills/blob/main/skills/xlsx/SKILL.md" \
  --description "Create and manipulate Excel spreadsheets" \
  --tags spreadsheet,excel,xlsx,data \
  --visibility public

# Register pdf skill (PDF document handling)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-register \
  --name pdf \
  --url "https://github.com/anthropics/skills/blob/main/skills/pdf/SKILL.md" \
  --description "Create and manipulate PDF documents" \
  --tags pdf,documents,conversion \
  --visibility public

# Register mcp-builder skill (MCP server development)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-register \
  --name mcp-builder \
  --url "https://github.com/anthropics/skills/blob/main/skills/mcp-builder/SKILL.md" \
  --description "Build MCP servers and tools for AI assistant integrations" \
  --tags mcp,coding,development,servers \
  --visibility public
```

### Other Skill CLI Commands

```bash
# List all skills
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-list

# Get skill details
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-get --path doc-coauthoring

# Check skill health
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-health --path doc-coauthoring

# Get SKILL.md content
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-content --path doc-coauthoring

# Search for skills
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-search --query "document"

# Toggle skill enabled/disabled
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-toggle --path doc-coauthoring --enabled false

# Rate a skill (1-5 stars)
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-rate --path doc-coauthoring --rating 5

# Get skill rating
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-rating --path doc-coauthoring

# Delete a skill
uv run python api/registry_management.py \
  --registry-url "$REGISTRY_URL" \
  --token-file "$TOKEN_FILE" \
  skill-delete --path doc-coauthoring
```

### Token File Format

The token file should be a JSON file with the following structure:

```json
{
  "tokens": {
    "access_token": "eyJ..."
  }
}
```

Or the simpler format:

```json
{
  "access_token": "eyJ..."
}
```

## API Reference

For complete API endpoint documentation, see:
- **OpenAPI Specification**: [api/openapi.json](../api/openapi.json) - Full API spec for writing custom curl commands
- **API Reference**: [API Reference](api-reference.md) - Human-readable endpoint documentation

## Related Documentation

- [Agent Skills Architecture](design/agent-skills-architecture.md)
- [Authentication](auth.md)
- [Federation](federation.md)
