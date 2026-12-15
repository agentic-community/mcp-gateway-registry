# Skills over MCP

The AI Registry tools server (`/airegistry-tools/`) can serve the registry's skills through the [MCP Skills extension (SEP-2640)](https://modelcontextprotocol.io/seps/2640-skills-extension). An app that supports the extension lists the skills a user may read when it connects, shows their names and descriptions to the model, and loads a skill's files only when the model asks for one. The model no longer has to decide to call `search_registry` or `list_skills` before it learns that a relevant skill exists.

The feature is off by default. Apps without the extension see no change, and the `list_skills`, `get_skill_content` and `search_registry` tools work as before.

## What an app sees

With the feature on, the AI Registry tools server:

- declares `io.modelcontextprotocol/skills` in its capabilities;
- answers `skills/list` and `skills/get` with each skill's frontmatter and a SHA-256 digest and size for every file;
- serves each file at `skill://<skill-name>/<file-path>` through `resources/read`.

The app checks every file against the listed digest and size, and compares the frontmatter it parses from `SKILL.md` with the listed frontmatter. A skill that fails either check is not loaded.

## Which apps work

The server uses fastmcp 4.2.0, which answers `skills/list` and `skills/get` only on MCP protocol revision 2026-07-28. Apps that connect with the older `initialize` handshake do not see the extension.

| App | Works | Notes |
|-----|-------|-------|
| Claude Code 2.1.331 or later | Yes (beta) | Skills appear in the slash menu as `<server>:<skill>`. Team and Enterprise plans need an owner to turn on "Skills over MCP" under Connectors |
| claude.ai | Not yet confirmed | Supports the extension; its connector protocol revision is unconfirmed |
| VS Code Copilot | No | Supports the extension but connects on 2025-11-25 |
| ChatGPT, Codex | No | Support is planned by OpenAI |

This table reflects published support as of December 2026.

## Turn it on

Run the steps in this order. Upgrading alone changes nothing, because the flag is off.

1. Grant the two new methods to existing scopes. The auth server checks every MCP method against the caller's scopes, and scopes created before this release do not list `skills/list` or `skills/get`, so non-admin users would get 403. The script adds both methods wherever a scope already grants `resources/read`:

    ```bash
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skills-mcp-methods.py           # dry run
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skills-mcp-methods.py --apply
    ```

    Scopes created after the upgrade get the methods automatically.

2. Prepare skill baselines. A skill is listed only when its integrity baseline has a hash for every file and holds the frontmatter parsed from the hashed `SKILL.md`. Skills registered before this release need the frontmatter added. Run the script inside the registry container, so it uses the registry's network guard and skill credentials. The registry image has no `uv`; use its virtual environment's Python:

    ```bash
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py
    docker compose exec registry /app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py --apply --limit 50
    ```

    On Amazon ECS, run it through ECS Exec (`enable_execute_command` on the registry service):

    ```bash
    aws ecs execute-command --cluster <cluster> --task <registry-task-id> --container registry \
      --interactive --command "/app/.venv/bin/python scripts/backfill-skill-mcp-baselines.py --apply --limit 50"
    ```

    The script never re-baselines a skill whose content drifted, and it ends with a list of skills that will still be left out, with the reason for each. `--skill <name>` processes one skill, and `--fill-missing-files` also hashes manifest files the baseline lacks.

3. Check what will be served:

    ```bash
    uv run python api/registry_management.py skill-mcp-manifests --show-skipped
    ```

4. Set the flag and restart the AI Registry tools server:

    | Surface | Setting |
    |---------|---------|
    | Docker Compose | `MCPGW_SKILLS_EXTENSION_ENABLED=true` in `.env` |
    | Terraform (ECS) | `mcpgw_skills_extension_enabled = true` |
    | Helm (EKS) | `mcpgw.app.skillsExtensionEnabled: true` |

5. Connect Claude Code as a non-admin user and check that the skills appear.

Leave the flag off when `REGISTRY_MODE=MCP_SERVERS_ONLY`, because the skill routes are off in that mode.

## Who sees which skills

A user sees a skill through the extension only if they can read its content through `GET /api/skills/{path}/content`. That covers the `list_skills` discovery grant, the skill's visibility (public, private to its owner, or limited to groups), and its enabled state. The read-only `view_all` permission does not widen this list, because the content endpoint does not honour it.

The server always calls the registry with the caller's own token. It never uses `REGISTRY_API_TOKEN` or M2M credentials for skills, even when they are set, so the list always reflects the caller's own access.

The gateway marks `skills/list` and `skills/get` results `cacheScope: "private"`, so no shared cache reuses one user's list for another.

## Why a skill is left out

The skill detail view shows "Served over MCP" or "Not served over MCP" with the reason. The CLI prints the same reason:

```bash
uv run python api/registry_management.py skill-mcp-status --path pdf-tools
```

| Reason | What to do |
|--------|------------|
| The skill is disabled | Enable it |
| The skill failed its security scan | Rescan it or clear the `security-pending` tag |
| No integrity baseline | Run the baseline backfill |
| Content changed since its baseline | Re-register the skill |
| The baseline predates the MCP Skills extension | Run the baseline backfill |
| No leading `---` frontmatter block | Move the metadata into a leading `---` block; a fenced `yaml` block is not frontmatter to an MCP app |
| An unquoted value YAML parsers read differently | Quote the value named in the reason, for example `beta: "yes"` |
| The frontmatter is over 8 KB | Shorten it |
| The frontmatter name differs from the registry name | Make them match |
| Some files have no hash | Run the baseline backfill with `--fill-missing-files` |
| Hashes for files no longer in the manifest | Refresh the skill's resources |

The unquoted-value rule exists because the registry parses frontmatter with YAML 1.1 rules and some apps use YAML 1.2. Values such as `yes`, `on`, `012` and `1e3` mean different things in the two, and the app would refuse the skill. Quoting the value makes it a string in both.

Refreshing a skill's resources (`POST /api/skills/{path}/refresh-resources`) hashes new manifest files and drops hashes of removed ones, so the skill stays listed. The response lists any new file it could not fetch under `unhashed_files`.

## Limits

- `skills/list` returns 100 skills per page.
- A skill can have at most 512 files and 16 MiB in total. Each file is capped at 512 KB, as for `get_skill_content`.
- Every listed skill adds its name and description to the model's context, so a user who can see hundreds of skills uses more context.
- Virtual servers do not pass skills through yet.

## API reference

| Endpoint | Purpose |
|----------|---------|
| `GET /api/skills/mcp-manifests` | The caller's served skills with frontmatter and per-file hashes, plus `skipped_count` |
| `GET /api/skills/{path}/mcp-status` | Whether one skill is served, and why not. 404 when the caller cannot read the skill |
| `GET /api/skills/{path}/content?encoding=base64` | The exact bytes of `SKILL.md` or a `resource`, in `content_base64` |
