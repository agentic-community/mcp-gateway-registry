# AI Registry Tools

An MCP server that provides AI agents with tools to discover and query MCP servers, tools, agents, and skills registered in the MCP Gateway Registry.

See the [What's New section](../README.md#whats-new) in the main README for the latest updates and features.

## What This Server Does

**AI Registry Tools** gives your AI coding assistants the ability to:
- **Search for MCP tools** using natural language queries
- **List all available MCP servers** in the registry
- **Discover AI agents** that can help with specific tasks
- **Find skills** (like Claude Code skills) available in the ecosystem
- **Check registry health** and statistics
- **Connect per-user OAuth servers** from inside the chat

This server is **automatically registered** in the MCP Gateway Registry and ready to use.

## Adding to Your AI Agent

To use AI Registry Tools with your coding assistant (Claude Code, Roo Code, Cline, etc.):

1. **Navigate to the registry web UI** at your registry URL
2. **Find the AI Registry Tools server card** in the servers list
3. **Click the gear icon** on the server card
4. **Follow the configuration instructions** to add it to your AI agent

The gear icon will provide ready-to-use configuration snippets for popular AI coding assistants.

## Available Tools

### intelligent_tool_finder

Search for MCP tools using natural language semantic search.

**Parameters:**
- `query` (string, required) - Natural language description of what you want to do
- `top_n` (integer, optional) - Number of results to return (default: 5, max: 100)

**Returns:**
```typescript
{
  results: Array<{
    tool_name: string;          // Name of the tool
    server_name: string;         // Server providing the tool
    description: string | null;  // Tool description
    score: number | null;        // Relevance score (0-1)
    path: string | null;         // Server path
  }>;
  query: string;                 // Your search query
  total_results: number;         // Number of results found
  status: "success" | "failed";
}
```

**Example Query:** "find tools to help me work with databases"

---

### list_services

List all MCP servers registered in the gateway.

**Parameters:** None

**Returns:**
```typescript
{
  services: Array<{
    server_name: string | null;  // Display name of the server
    path: string;                // URL path (e.g., '/weather-api')
    description: string | null;   // Server description
    enabled: boolean;            // Whether server is active
    tags: string[];              // Server tags
    tool_count: number | null;   // Number of tools provided
  }>;
  total_count: number;           // Total servers
  enabled_count: number;         // Number of enabled servers
  status: "success" | "failed";
}
```

---

### list_agents

List all AI agents registered in the gateway.

**Parameters:** None

**Returns:**
```typescript
{
  agents: Array<{
    name: string | null;         // Agent name
    description: string | null;  // Agent description
    tags: string[];              // Agent tags
    created_at: string | null;   // ISO timestamp
  }>;
  total_count: number;           // Total agents
  status: "success" | "failed";
}
```

---

### list_skills

List all skills (Claude Code skills, etc.) registered in the gateway.

**Parameters:** None

**Returns:**
```typescript
{
  skills: Array<{
    path: string;                // Skill path
    name: string | null;         // Skill name
    description: string | null;  // Skill description
    tags: string[];              // Skill tags
    created_at: string | null;   // ISO timestamp
  }>;
  total_count: number;           // Total skills
  status: "success" | "failed";
}
```

---

### get_custom_entity

Fetch one record of a custom catalog type, including the `attributes` its type defines. Search results for custom records leave the attributes out, so call this with the `path` of a record that `search_registry` returned in its `custom` array.

**Parameters:**
- `path` (string, required) - The record path as `/{type}/{uuid}`, for example `/data_product/3f2b8c1e-9d4a-4b7e-8f21-6a5c0d9e7b13`

The tool checks `path` against the same type and UUID rules the registry route enforces. It rejects anything else, including traversal and encoded slashes, without calling the registry. The registry applies its own per-type and per-record view checks. It answers `HTTP 404` both for a record that does not exist and for one the caller may not view, so the two cases look the same in `error`.

**Returns:**
```typescript
{
  path: string;                  // Record path
  record?: {                     // CustomEntityInfo
    path: string;
    entity_type: string;         // Custom type name
    name: string;
    description: string | null;
    visibility: string | null;
    owner: string | null;
    tags: string[];
    enabled: boolean | null;
    num_stars: number | null;    // Average rating, 0-5
    created_at: string | null;   // ISO timestamp
    updated_at: string | null;   // ISO timestamp
    attributes: Record<string, any>;  // Fields the custom type defines
  };
  error?: string;                // Set when status is "failed"
  status: "success" | "failed";
}
```

---

### manage_connections

Show which per-user OAuth servers (egress mode `oauth_user`) the caller has connected, with a sign-in link for each one that is not connected or needs reconnect. PAT servers are not listed, because their tokens are submitted on the registry's Connected Accounts page.

Requires per-user egress authentication (`EGRESS_AUTH_ENABLED=true`) on the registry. If it is disabled, the tool fails with HTTP 404. Clients that support [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) and allow `resources/read` on `airegistry-tools` render the Connections panel (`ui://airegistry/connections`). From the panel the user opens each server's sign-in page in the browser using the same gateway account, and the row updates once consent completes. The panel can also disconnect a server. Other clients receive the same JSON payload with a plain-text `summary` containing one sign-in link per server that is not connected.

Row status matches the web UI's connect dialog: a missing vault entry is `not_connected`, a failed refresh or an `expires_at` timestamp in the past is `needs_reconnect`, and an active unexpired (or non-expiring) entry is `connected`. Note that the gateway may still refresh an expired access token automatically on the next tool call when a refresh token is stored.

The tool calls the registry with the caller's own token, never `REGISTRY_API_TOKEN` or the M2M token, because these routes answer for whoever is signed in. It reads `GET /api/egress-auth/available-servers` and `GET /api/egress-auth/connections`, the same data as the web UI's connect dialog.

**Parameters:** None

**Returns:**
```typescript
{
  connections: Array<{
    server_path: string;
    server_name: string;
    provider: string;            // Egress OAuth provider of the server
    status: "connected" | "needs_reconnect" | "not_connected";
    scopes: string[];
    expires_at: string | null;   // ISO timestamp
    last_refreshed_at: string | null;
    connect_url: string;         // Gateway /oauth2/egress/connect URL for the server
  }>;
  summary?: string;              // Plain-text status, set when status is "success"
  error?: string;                // Set when status is "failed"
  status: "success" | "failed";
}
```

---

### disconnect_connection

Remove the caller's own stored sign-in for one per-user OAuth server. The Connections panel calls it after the user confirms. Its MCP Apps visibility is `["app"]` (a host-enforced audience declaration, not a server-side access boundary), and it is annotated `destructiveHint: true` so clients that expose it directly confirm with the user first.

**Parameters:**
- `provider` (string, required) - The server's provider, as `manage_connections` lists it
- `server_path` (string, required) - The server path, as `manage_connections` lists it, for example `/atlassian`

The tool rejects a malformed `provider` or `server_path` without calling the registry. It then checks the caller's current `oauth_user` servers before sending `DELETE /api/egress-auth/connections/{provider}/{server_path}` with the caller's token, refusing PAT servers and servers the caller cannot reach.

**Returns:**
```typescript
{
  provider?: string;
  server_path?: string;
  error?: string;                // Set when status is "failed"
  status: "revoked" | "failed";
}
```

---

### healthcheck

Get registry health status and statistics.

**Parameters:** None

**Returns:**
```typescript
{
  // Dynamic fields from registry health endpoint
  // May include: total_servers, enabled_servers,
  // total_tools, uptime, version, etc.
  [key: string]: any;
  status: "success" | "failed";
}
```

## Use Cases

### For AI Coding Assistants

**Discover new capabilities:**
```
You: "What tools are available for working with AWS?"
AI: *calls intelligent_tool_finder(query="AWS tools")*
AI: "I found 12 AWS-related tools including aws-kb for documentation,
     aws-bedrock for AI models, and cloudformation for infrastructure..."
```

**Check what's available:**
```
You: "Show me all MCP servers in the registry"
AI: *calls list_services()*
AI: "There are 47 MCP servers registered, including weather-api,
     github-mcp, slack-tools, and more..."
```

**Find specialized agents:**
```
You: "Are there any agents that can help with travel planning?"
AI: *calls list_agents()*
AI: "Yes, there's a travel-assistant-agent that can help with
     flight bookings, hotel searches, and itinerary planning."
```

**Use a tool you just found:**

The server tells the agent two ways to use a discovered tool. The recommended way is to add the server's `endpoint_url` to the MCP client (for Claude Code, `claude mcp add --transport http --scope user <name> <endpoint_url>`). The client then signs you in with OAuth, so the agent never handles a token. The new tools usually appear only after a session restart.

If the agent can run shell commands, it can also call the tool right away: it POSTs MCP JSON-RPC (`initialize`, `notifications/initialized`, then `tools/call`) to the `endpoint_url` with curl. It reads the bearer token from the `REGISTRY_TOKEN` environment variable, and asks you to export it when the variable is unset. Your MCP client's own OAuth token is not visible to the agent, so this path needs a token of its own. Get one from the registry UI and export it in the shell you start the agent from.

```
You: "Look up how Cloudflare Workers handle cron triggers"
AI: *calls search_registry(query="cloudflare documentation")*
AI: *finds the cloudflare-docs server and its search tool, with inputSchema*
AI: *asks permission, then runs curl against the endpoint_url: initialize,
     notifications/initialized, tools/call*
AI: "Cloudflare's docs say a Worker declares cron triggers in wrangler.toml..."
```

Each request goes through the gateway as the user, so the gateway applies the user's own grants to every call. The client asks the user to approve each shell command, and the approval prompt shows the tool name and its arguments. If the server needs the user to connect an account first (third-party OAuth), the result carries a connect URL. The agent shows that URL to the user and retries once the user has connected.

### For Agents Your Application Runs

An agent built in code (LangGraph, Strands, the Claude Agent SDK, a hosted bot) does not need a person to add each server. The application holds the user's token and opens the MCP session itself, so the model never sees the token. [`agents/discovered_tool_client.py`](../agents/discovered_tool_client.py) shows the pattern in two functions:

- `search_tools(registry_url, token, query)` calls the registry's semantic search and returns each matching tool with its `endpoint_url` and `inputSchema`.
- `call_discovered_tool(tool, registry_url, token, arguments)` opens an MCP session to that `endpoint_url` through the gateway and calls the tool.

```python
from discovered_tool_client import call_discovered_tool, search_tools

tools = await search_tools(registry_url, token, "cloudflare documentation")
result = await call_discovered_tool(tools[0], registry_url, token, {"query": "cron triggers"})
```

`call_discovered_tool` sends the token only to the registry's own origin, and refuses any `endpoint_url` on a different scheme, host or port, because a registrant controls that value. The gateway checks the user's grants on every call, but it cannot tell whether the user meant to make the call, so the application should ask the user before running a tool that changes anything.

The same file runs as a command line tool, which is a quick way to check a token and a tool before wiring them into an agent. Several servers can offer a tool with the same name; add `--server-path` to pick one, or the tool runs on the first match and the log names the others:

```bash
export REGISTRY_TOKEN=<access token from the registry UI>
uv run python agents/discovered_tool_client.py --registry-url https://registry.example.com \
    --query "cloudflare documentation" \
    --tool search_cloudflare_documentation --arguments '{"query": "cron triggers"}'
```

### For Development Workflows

- **Tool discovery during development** - Find the right MCP tool before building custom solutions
- **Registry exploration** - Understand what's available in your organization's MCP ecosystem
- **Integration planning** - Identify which servers and tools to integrate into your projects
- **Capability mapping** - Map business requirements to available MCP tools

## Authentication

All tools require bearer token authentication. The authentication is handled automatically when you configure the server through your AI agent's settings.

**How authentication works:**
1. Your AI agent includes an `Authorization: Bearer <token>` header with each request
2. AI Registry Tools forwards this token to the registry API
3. The registry validates your token and returns the requested data

**If you see authentication errors:**
- Verify your token is valid and not expired
- Check that your token has appropriate permissions in the registry
- Contact your registry administrator if issues persist

## Technical Architecture

```
AI Agent → AI Registry Tools → MCP Gateway Registry
         (MCP Protocol)      (HTTP/JSON API)
         Bearer Token        Token Forwarding
```

**Design principles:**
- **Lightweight** - Minimal dependencies, fast startup
- **Stateless** - No session management, horizontally scalable
- **Pass-through authentication** - Tokens forwarded to registry
- **Protocol adapter** - Translates MCP tool calls to HTTP API requests

## Configuration

AI Registry Tools is configured via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `REGISTRY_BASE_URL` | `http://localhost` | Registry API endpoint |
| `HOST` | `127.0.0.1` | Bind host (use `0.0.0.0` for Docker/K8s) |
| `PORT` | `8003` | Server port |

For Docker/Kubernetes deployments, the registry automatically configures these variables.

## Support

- **Documentation**: See the MCP Gateway Registry docs
- **Issues**: Report issues in the main registry repository
- **Configuration help**: Use the gear icon on the server card for setup guidance

---

**Server Status**: Auto-registered and ready to use
**Protocol**: Model Context Protocol (MCP)
**Transport**: Streamable HTTP
**Authentication**: Bearer token (forwarded to registry)
