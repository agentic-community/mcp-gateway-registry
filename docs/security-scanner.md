# MCP Security Scanner - Supply Chain Security for MCP Servers, A2A Agents, and Agent Skills

## Introduction

[Watch the Security Scanning Demo Video](https://github.com/user-attachments/assets/9450f027-ef7f-4ed7-a55c-ce970bf26fd8)

As organizations integrate Model Context Protocol (MCP) servers, Agent-to-Agent (A2A) agents, and Agent Skills into their AI workflows, supply chain security becomes critical. These third-party components provide tools, capabilities, and behavioral guidance to AI systems, making them potential vectors for security vulnerabilities, malicious code injection, and data exfiltration.

The MCP Gateway Registry addresses this challenge by integrating automated security scanning powered by three specialized tools:

- **[Cisco AI Defence MCP Scanner](https://github.com/cisco-ai-defense/mcp-scanner)** - For MCP server security analysis
- **[Cisco AI Defence A2A Scanner](https://github.com/cisco-ai-defense/a2a-scanner)** - For Agent-to-Agent protocol security analysis
- **[Cisco AI Defense Skill Scanner](https://github.com/cisco-ai-defense/cisco-ai-skill-scanner)** - For Agent Skills (SKILL.md files) security analysis

These open-source security tools perform deep analysis of MCP servers, A2A agents, and Agent Skills to identify vulnerabilities before they can be exploited in production environments.

**GitHub Repositories:**
- MCP Scanner: https://github.com/cisco-ai-defense/mcp-scanner
- A2A Scanner: https://github.com/cisco-ai-defense/a2a-scanner
- Skill Scanner: https://github.com/cisco-ai-defense/cisco-ai-skill-scanner

### Security Scanning Workflows

The registry implements multiple complementary security scanning workflows for MCP servers, A2A agents, and Agent Skills:

#### MCP Server Scanning
1. **Automated Scanning During Server Registration** - Every new server is scanned before being made available to AI agents
2. **Manual On-Demand Scans via API** - Administrators can trigger security scans for specific servers
3. **Query Scan Results via API** - View detailed security scan results for any registered server
4. **Periodic Registry Scans** - Comprehensive security audits across all enabled servers in the registry

#### A2A Agent Scanning
1. **Automated Scanning During Agent Registration** - Every new agent is scanned before being enabled in the registry
2. **Manual On-Demand Agent Scans via API** - Administrators can trigger security scans for specific agents
3. **Query Agent Scan Results** - View detailed security scan results for any registered agent

#### Agent Skills Scanning
1. **Automated Scanning During Skill Registration** - Every new skill (SKILL.md file) is scanned before being made available
2. **Manual On-Demand Skill Scans via API** - Administrators can trigger security scans for specific skills
3. **Query Skill Scan Results via API** - View detailed security scan results for any registered skill

These workflows ensure continuous security monitoring throughout the MCP server, A2A agent, and Agent Skills lifecycle, from initial registration through ongoing operations.

### Architecture Diagram

```mermaid
sequenceDiagram
    autonumber

    participant Client as Client/Admin
    participant Registry as MCP Gateway Registry<br/>(Scan Orchestrator + MongoDB-CE/DocumentDB)
    participant Scanner as Cisco AI Defense<br/>(YARA | LLM | Cisco Proprietary)
    participant Target as MCP Server / A2A Agent

    %% Registration-time scanning
    rect rgb(225, 245, 254)
        note over Client,Target: Registration-Time Scanning (Server or Agent)
        Client->>Registry: Register Server/Agent
        Registry->>Target: Connect & Fetch Tools/Skills
        Target-->>Registry: Tool/Skill Definitions

        Registry->>Scanner: Analyze with configured scanner(s)
        Note right of Scanner: Configured via env vars:<br/>SECURITY_ANALYZERS=yara<br/>or yara,llm<br/>or cisco
        Scanner-->>Registry: Findings (severity, threats)

        alt SAFE - No Critical/High Issues
            Registry->>Registry: Store (enabled=true)
        else UNSAFE - Critical/High Issues Found
            Registry->>Registry: Store (enabled=false, tag=security-pending)
        end

        Registry-->>Client: Registration Response + Scan Summary
    end

    %% On-demand scanning
    rect rgb(255, 243, 224)
        note over Client,Target: On-Demand Scanning (Admin API)
        Client->>Registry: POST /api/servers/{path}/rescan<br/>or POST /api/agents/{path}/rescan
        Registry->>Target: Connect & Fetch Tools/Skills
        Target-->>Registry: Tool/Skill Definitions

        Registry->>Scanner: Analyze with configured scanner(s)
        Scanner-->>Registry: Findings (severity, threats)

        Registry->>Registry: Update Status & Store Results
        Registry-->>Client: Scan Results Response
    end
```

## Security Scanning During Server Registration

The registry scans a new remote MCP server before nginx routes requests to it.
Changing `proxy_pass_url` through PUT, PATCH or the edit form starts a new scan.
The server card shows “Waiting for security scan” and the API reports
`security_scan_pending: true`. The server can pass a health check during that
time, but nginx omits its route and virtual servers skip the backend.

A passing scan lets the usual health and enablement checks decide when to route.
An unsafe verdict applies the existing server or tool blocks. If the scanner
cannot finish, `SECURITY_BLOCK_ON_SCAN_FAILURE` controls the outcome. The registry
ignores a result for a superseded address and retries interrupted scans on startup.
An admin can rescan a waiting server. Rescanning an unchanged server that already
has a route does not put it on hold.

Existing servers keep their routes on upgrade. This setting only affects local
registration scans. It does not start scans for federated records. Turning off
scanning or setting `SECURITY_SCAN_HOLD_ROUTE_ENABLED=false` lets traffic reach
a healthy, enabled server before the scan returns.

### Command Format

```bash
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost register --config <config-file>
```

**Parameters:**
- `<config-file>`: JSON configuration file containing server details
- Security scanning is automatically enabled by default (configured via environment variables)

**Environment Variables for Security Scanning:**
- `SECURITY_SCAN_ENABLED=true` - Enable/disable security scanning (default: true)
- `SECURITY_SCAN_ON_REGISTRATION=true` - Scan during registration (default: true)
- `SECURITY_SCAN_HOLD_ROUTE_ENABLED=true` - Wait for the registration scan before routing (default: true)
- `SECURITY_BLOCK_UNSAFE_SERVERS=true` - Auto-disable unsafe servers (default: true)
- `SECURITY_ANALYZERS=yara` - Comma-separated list of analyzers (default: yara). The `llm` analyzer is currently unavailable; see [LLM Analyzer](#llm-analyzer).
- `SECURITY_SCAN_TIMEOUT=60` - Scan timeout in seconds (default: 60)
- `MCP_SCANNER_LLM_API_KEY=<key>` - API key for LLM analyzer (optional)

### Example: Registering Cloudflare Documentation Server

**Configuration File** (`cli/examples/cloudflare-docs-server-config.json`):

```json
{
  "server_name": "Cloudflare Documentation MCP Server",
  "description": "Search Cloudflare documentation and get migration guides",
  "path": "/cloudflare-docs",
  "proxy_pass_url": "https://docs.mcp.cloudflare.com/mcp",
  "supported_transports": ["streamable-http"]
}
```

**Registering the Server (Security Scan Automatic):**

```bash
# Register with automatic security scan (default YARA analyzer)
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost register --config cli/examples/cloudflare-docs-server-config.json

# To use LLM analyzer, set environment variable first
export MCP_SCANNER_LLM_API_KEY=sk-your-api-key
export SECURITY_ANALYZERS=yara,llm
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost register --config cli/examples/cloudflare-docs-server-config.json
```

### Security Scan Results

The scanner analyzes each tool provided by the MCP server and generates a detailed security report. Here's an example of scan results for the Cloudflare Documentation server:

**Scan Output** (`security_scans/docs.mcp.cloudflare.com_mcp.json`):

```json
{
  "analysis_results": {
    "yara_analyzer": {
      "findings": [
        {
          "tool_name": "search_cloudflare_documentation",
          "severity": "SAFE",
          "threat_names": [],
          "threat_summary": "No threats detected",
          "is_safe": true
        },
        {
          "tool_name": "migrate_pages_to_workers_guide",
          "severity": "SAFE",
          "threat_names": [],
          "threat_summary": "No threats detected",
          "is_safe": true
        }
      ]
    }
  },
  "tool_results": [
    {
      "tool_name": "search_cloudflare_documentation",
      "tool_description": "Search the Cloudflare documentation...",
      "status": "completed",
      "is_safe": true,
      "findings": {
        "yara_analyzer": {
          "severity": "SAFE",
          "threat_names": [],
          "threat_summary": "No threats detected",
          "total_findings": 0
        }
      }
    },
    {
      "tool_name": "migrate_pages_to_workers_guide",
      "tool_description": "ALWAYS read this guide before migrating Pages projects to Workers.",
      "status": "completed",
      "is_safe": true,
      "findings": {
        "yara_analyzer": {
          "severity": "SAFE",
          "threat_names": [],
          "threat_summary": "No threats detected",
          "total_findings": 0
        }
      }
    }
  ]
}
```

### What Happens When a Scan Fails

If the security scan detects critical or high severity vulnerabilities:

1. **Server is Added but Disabled** - The server is registered in the database but marked as `disabled`
2. **Security-Pending Tag** - The server receives a `security-pending` tag to flag it for review
3. **AI Agents Cannot Access** - Disabled servers are excluded from agent discovery and tool routing
4. **Visible in UI** - The server appears in the registry UI with clear indicators of its security status
5. **Detailed Report Generated** - A comprehensive JSON report is saved to `security_scans/` directory

**Console Output for Failed Scan:**

```
=== Security Scan ===
Scanning server for security vulnerabilities...
Security scan failed - Server has critical or high severity issues
Server will be registered but marked as UNHEALTHY with security-pending status

Security Issues Found:
  Critical: 2
  High: 3
  Medium: 1
  Low: 0

Detailed report: security_scans/scan_example.com_mcp_20251022_103045.json

=== Security Status Update ===
Marking server as UNHEALTHY due to failed security scan...
Server registered but flagged as security-pending
Review the security scan report before enabling this server

Service example-server successfully added and verified
WARNING: Server failed security scan - Review required before use
```

**Screenshot:**

![Failed Security Scan - Server in Disabled State with Security-Pending Tag](img/failed_scan.png)

*Servers that fail security scans are automatically added in disabled state with a `security-pending` tag, requiring administrator review before being enabled.*

This workflow ensures that vulnerable servers never become accessible to AI agents without explicit administrator review and remediation.

## When the Scan Could Not Run at All

The section above is about a scan that *found* something. A scan can also fail to produce a verdict: the endpoint refused the connection, the session timed out, the SKILL.md would not download. The scanner reports that as `scan_failed=true`, with `is_safe=false` and all four severity counts at zero, so on the numbers it looks identical to a clean pass that happened to be unsafe.

`SECURITY_BLOCK_ON_SCAN_FAILURE` decides what to do with that. It applies to servers, agents and skills alike.

```bash
# Default. A scan that could not complete disables the asset, as in earlier
# releases.
SECURITY_BLOCK_ON_SCAN_FAILURE=true

# The asset stays enabled. It is still tagged security-pending either way.
SECURITY_BLOCK_ON_SCAN_FAILURE=false
```

The default is `true`, so behaviour is unchanged from earlier releases until you opt out.

**When to set it to `false`.** Some endpoints can never produce a conclusive scan. An MCP server behind per-user egress OAuth has no credential to offer the scanner at registration, so its scan fails every time. Because registration re-runs the scan, any edit to such a server's definition disables it, and a disabled server drops out of the generated nginx config, so calls to it stop being routed at all rather than failing with a clear error. If that describes your deployment, set this to `false`.

**What you give up.** An asset the scanner never assessed stays enabled and serving. You are relying on the `security-pending` tag to tell you about it, which is why that tag is applied on both paths and independently of whether blocking is on. It shows on the asset card's shield icon, in `GET /api/servers`, and in the `/security-scan` endpoints, which all return `scan_failed` so you can tell "could not reach this" apart from "found something here".

Turning this off does not relax anything about assets the scanner *did* reach a verdict on. `SECURITY_BLOCK_UNSAFE_SERVERS` and its agent and skill equivalents still govern those.

## Per-Tool Blocking: Keeping a Server Up With Only Its Unsafe Tools Blocked

The default above is all-or-nothing. A server with twelve safe tools and one tool flagged CRITICAL is switched off entirely, and operators lose the eleven working tools to quarantine one. An AWS documentation server is a real example: a scan flagged 2 of its 6 tools for prompt injection, so the all-or-nothing response costs you the 4 clean tools as well, including `aws___list_regions` and `aws___read_documentation`.

`SECURITY_ALLOW_UNSAFE_SERVERS=true` adds a middle setting. A failing scan then leaves the server **enabled** and blocks only the tools flagged CRITICAL or HIGH.

```bash
# Both are required: the opt-in only has effect while blocking is on.
SECURITY_BLOCK_UNSAFE_SERVERS=true
SECURITY_ALLOW_UNSAFE_SERVERS=true
```

Default is `false`, so behaviour is unchanged until you opt in.

### What a blocked tool means

| Surface | Behaviour |
|---------|-----------|
| `tools/call` | rejected with 403, ahead of the scope check, so an admin or wildcard scope cannot bypass it |
| `tools/list` through the gateway | the tool is absent |
| Semantic search and `intelligent_tool_finder` | the tool is absent |
| `server.json` | the tool is absent |
| Registry UI and `GET /api/servers` | the tool is listed, marked `blocked` with the reason, so an operator can see and act on it |

Hiding a blocked tool from the agent-facing surfaces is a security requirement, not a tidiness one. A tool earns a `HIGH:PROMPT INJECTION` block because its **description** carries the injection, and `tools/list` and search are what hand descriptions to a model. Refusing the call while still advertising the description would stop the wrong half of the attack.

### When the block is applied

Auto-blocking runs wherever a scan completes: at registration, and on a rescan. Enabling the flag does **not** retroactively block anything, so an existing server needs a rescan before its blocks appear:

```bash
uv run python api/registry_management.py --token-file .token rescan --path /context7
```

If the scan marks a server unsafe but blames no individual tool (a server-level finding), there is nothing to block per tool and the whole server is disabled, exactly as it would be with the opt-in off. The setting narrows the response where it can; it never widens what is reachable.

### Blocking or unblocking a tool by hand

An administrator can override either way. In the UI, open a server's **Tools** dialog: each tool has a toggle, and a blocked tool is struck through with a `BLOCKED` badge and its reason.

From the CLI, with the `toggle_service` permission:

```bash
# Block one tool. The server and its other tools keep working.
uv run python api/registry_management.py --token-file .token \
  toggle-tool --path /context7 --tool resolve-library-id --enabled false

# Unblock it.
uv run python api/registry_management.py --token-file .token \
  toggle-tool --path /context7 --tool resolve-library-id --enabled true
```

Or through the Python client:

```python
from registry_client import RegistryClient

client = RegistryClient(registry_url="https://your-registry", token=token)
client.toggle_tool("/context7", "resolve-library-id", enabled=False)
```

**A manual decision outranks the scanner and survives rescans.** An unblock is stored as `source="admin"` rather than deleted, and reconciliation preserves admin entries. Without that, the next scan would re-block a tool the scanner still flags and the override would be meaningless. The same holds in reverse: a tool you blocked by hand stays blocked even if a later scan finds it clean.

### Endpoints

| Method | Endpoint | Authentication |
|--------|----------|----------------|
| POST | `/api/toggle-tool/{path}` | session cookie (used by the UI) |
| POST | `/api/servers/toggle-tool/{path}` | bearer token (used by the CLI and client) |

Both take `{"tool_name": "...", "enabled": true|false}` and enforce identical authorization.

### Limitations

- A tool whose name contains `.` or starts with `$` cannot be blocked, because names are stored as document keys. The API rejects the attempt rather than writing a block that would silently never apply, and auto-blocking skips such a tool with a warning.
- When every tool on a server is blocked, the server stays enabled while serving nothing. It reads as healthy to a client and is not.

## Manual On-Demand Security Scans (API)

Administrators can trigger manual security scans for specific servers using the REST API or CLI commands. This is useful for:
- Re-scanning servers after updates or patches
- On-demand security assessments
- Validating security fixes
- Regular compliance checks

### API Endpoints

#### Trigger Security Scan (Admin Only)

**Endpoint:** `POST /api/servers/{path}/rescan`

**Description:** Initiates a new security scan for the specified server and returns the results.

**Clearing `security-pending`:** when a rescan passes, the registry removes the `security-pending` tag that a failing scan added. The same applies to `POST /api/agents/{path}/rescan` and to skill rescans. The scanner does not record who added the tag, so the registry reads it from the scan history: the tag stays if the scan before this one also passed, because then a person added it afterwards. The one case this misjudges is a tag added by hand while the last scan was failing; a passing rescan clears it.

**When a scan fails:** the error in the scan view names the exception type and, where it applies, the likely cause. It mentions a missing credential only when the server is configured with one (a backend auth scheme, a discovery identity, or an OBO exchange). It notes when the registry reached the server by adding `/mcp` to its URL, which is the usual cause when the real endpoint lives elsewhere; set `mcp_endpoint` and rescan. The message never includes the URL itself. The scanner does not report the HTTP status, so the message cannot either.

**Authentication:** JWT Bearer token or session cookie

**Authorization:** Requires admin privileges

**Example using CLI:**

```bash
# Trigger security scan for a specific server
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost rescan --path /cloudflare-docs
```

**Example Output:**

```
Security scan completed for server '/cloudflare-docs':
  Status: SAFE
  Scan timestamp: 2025-12-15T15:24:46.956393Z
  Analyzers used: yara

  Severity counts:
    Critical: 0
    High: 0
    Medium: 0
    Low: 0
```

**Example using curl:**

```bash
curl -X POST http://localhost/api/servers/cloudflare-docs/rescan \
  -H "Authorization: Bearer $JWT_TOKEN"
```

#### Query Scan Results

**Endpoint:** `GET /api/servers/{path}/security-scan`

**Description:** Retrieves the latest security scan results for a server, including detailed threat analysis and tool-level findings.

**Authentication:** JWT Bearer token or session cookie

**Authorization:** Requires admin privileges or access to the server

**Example using CLI:**

```bash
# Get security scan results
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost security-scan --path /cloudflare-docs

# Get results in JSON format
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost security-scan --path /cloudflare-docs --json
```

**Example Output:**

```
Security scan results for server '/cloudflare-docs':

  Analyzer: yara_analyzer
    Findings: 2
      - search_cloudflare_documentation: SAFE
      - migrate_pages_to_workers_guide: SAFE

  Total tools scanned: 2
  Safe tools: 2
```

**Example using curl:**

```bash
curl -X GET http://localhost/api/servers/cloudflare-docs/security-scan \
  -H "Authorization: Bearer $JWT_TOKEN"
```

### Python Client Library

The registry includes a Python client library with built-in security scan support:

```python
from api.registry_client import RegistryClient

# Initialize client
client = RegistryClient(
    registry_url="http://localhost",
    token_file=".oauth-tokens/ingress.json"
)

# Trigger security scan
scan_result = client.rescan_server(path="/cloudflare-docs")
print(f"Scan Status: {'SAFE' if scan_result.is_safe else 'UNSAFE'}")
print(f"Critical Issues: {scan_result.critical_issues}")

# Get scan results
results = client.get_security_scan(path="/cloudflare-docs")
for analyzer_name, analyzer_data in results.analysis_results.items():
    print(f"Analyzer: {analyzer_name}")
    print(f"  Findings: {len(analyzer_data.get('findings', []))}")
```

### Scan Results Storage

All security scan results are automatically saved to the `security_scans/` directory:

- **Latest Scans:** `security_scans/<server-url>.json`
- **Archived Scans:** `security_scans/YYYY-MM-DD/scan_<server-url>_YYYYMMDD_HHMMSS.json`

The results can be queried via the API or accessed directly from the filesystem.

## A2A Agent Security Scanning

The registry provides comprehensive security scanning for Agent-to-Agent (A2A) protocol agents using the [Cisco AI Defence A2A Scanner](https://github.com/cisco-ai-defense/a2a-scanner). This ensures that agents registered in the system are safe and compliant with security standards before being made available.

### Automated Scanning During Agent Registration

When registering a new A2A agent, security scanning is automatically performed as part of the registration workflow.

**Command Format:**

```bash
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-register --config <agent-card-file>
```

**Environment Variables for Agent Security Scanning:**
- `AGENT_SECURITY_SCAN_ENABLED=true` - Enable/disable agent security scanning (default: true)
- `AGENT_SECURITY_SCAN_ON_REGISTRATION=true` - Scan during registration (default: true)
- `AGENT_SECURITY_BLOCK_UNSAFE_AGENTS=true` - Auto-disable unsafe agents (default: true)
- `AGENT_SECURITY_ANALYZERS=yara,spec` - Comma-separated list of analyzers (default: yara,spec). The `llm` analyzer is currently unavailable; see [LLM Analyzer](#llm-analyzer).
- `AGENT_SECURITY_SCAN_TIMEOUT=60` - Scan timeout in seconds (default: 60)
- `AGENT_SECURITY_ADD_PENDING_TAG=true` - Add security-pending tag to unsafe agents (default: true)

**Example: Registering Flight Booking Agent**

```bash
# Register agent with automatic security scan
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-register \
  --config cli/examples/flight_booking_agent_card.json
```

**Example Output:**

```json
{
  "message": "Agent registered successfully",
  "agent": {
    "name": "Flight Booking Agent",
    "path": "/flight-booking",
    "url": "http://flight-booking-agent:9000/",
    "num_skills": 5,
    "is_enabled": true
  }
}
```

The agent is automatically enabled if it passes the security scan. If vulnerabilities are detected, the agent is registered but disabled with a `security-pending` tag.

### Manual On-Demand Agent Scans (API)

Administrators can trigger manual security scans for specific agents using CLI commands or the REST API.

#### Trigger Agent Security Scan (Admin Only)

**Endpoint:** `POST /api/agents/{path}/rescan`

**Description:** Initiates a new security scan for the specified agent and returns the results.

**Authentication:** JWT Bearer token or session cookie

**Authorization:** Requires admin privileges

**Example using CLI:**

```bash
# Trigger security scan for a specific agent
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-rescan --path /flight-booking
```

**Example Output:**

```
Security scan completed for agent '/flight-booking':
  Status: SAFE
  Scan timestamp: 2025-12-17T19:05:37.499170Z
  Analyzers used: yara, spec

  Severity counts:
    Critical: 0
    High: 0
    Medium: 0
    Low: 0

  Output file: /app/agent_security_scans/flight-booking.json
```

**Example with JSON output:**

```bash
# Get JSON format output
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-rescan --path /flight-booking --json
```

### Query Agent Scan Results

Agent security scan results are stored in the `agent_security_scans/` directory and can be accessed directly:

**Storage Locations:**
- **Latest Scans:** `agent_security_scans/<agent-path>.json`
- **Archived Scans:** `agent_security_scans/YYYY-MM-DD/scan_<agent-path>_YYYYMMDD_HHMMSS.json`

**Viewing scan results:**

```bash
# Set registry container variable
export REGISTRY_CONTAINER=$(docker ps --filter "name=registry" --format "{{.Names}}" | grep "registry-1")

# View scan results inside container
docker exec $REGISTRY_CONTAINER cat /app/agent_security_scans/flight-booking.json | jq '.'

# Copy scan results to local machine
docker cp $REGISTRY_CONTAINER:/app/agent_security_scans/flight-booking.json ./flight_booking_scan.json
```

**Example Scan Result:**

```json
{
  "analysis_results": {},
  "scan_results": {
    "target_name": "Flight Booking Agent",
    "target_type": "agent_card",
    "status": "completed",
    "analyzers": ["yara", "heuristic", "spec", "endpoint"],
    "findings": [],
    "metadata": {
      "agent_id": null,
      "url": "http://flight-booking-agent:9000/"
    },
    "total_findings": 0,
    "high_severity_count": 0
  }
}
```

### Python Client Library for Agent Scanning

```python
from api.registry_client import RegistryClient

# Initialize client
client = RegistryClient(
    registry_url="http://localhost",
    token_file=".oauth-tokens/ingress.json"
)

# Trigger agent security scan
scan_result = client.rescan_agent(path="/flight-booking")
print(f"Scan Status: {'SAFE' if scan_result.is_safe else 'UNSAFE'}")
print(f"Critical Issues: {scan_result.critical_issues}")
print(f"Analyzers Used: {', '.join(scan_result.analyzers_used)}")
```

### What Happens When an Agent Scan Fails

If the security scan detects critical or high severity vulnerabilities:

1. **Agent is Registered but Disabled** - The agent is added to the database but marked as `is_enabled=false`
2. **Security-Pending Tag** - The agent receives a `security-pending` tag to flag it for review
3. **Excluded from Discovery** - Disabled agents are not returned in agent discovery queries
4. **Detailed Report Generated** - A comprehensive JSON report is saved to `agent_security_scans/` directory

Administrators must review the security scan results and remediate any issues before manually enabling the agent.

A scan that could not run at all is a separate case, governed by `SECURITY_BLOCK_ON_SCAN_FAILURE`. See [When the Scan Could Not Run at All](#when-the-scan-could-not-run-at-all); the setting is shared across servers, agents and skills.

## Agent Skills Security Scanning

The registry provides comprehensive security scanning for Agent Skills (SKILL.md files) using the [Cisco AI Defense Skill Scanner](https://github.com/cisco-ai-defense/cisco-ai-skill-scanner). This ensures that skills registered in the system are safe and do not contain malicious instructions, prompt injection attempts, or other security threats before being made available to AI coding assistants.

### Automated Scanning During Skill Registration

When registering a new Agent Skill, security scanning is automatically performed as part of the registration workflow.

The scanner checks exactly the bytes the registry fetched and fingerprinted, every file of the skill included (SKILL.md and its companion scripts, references, agents and assets), not a separate download. The same scan runs when an update changes the skill's URL, when an owner accepts new content (`accept_new_content: true`), when `refresh-resources` adds files, and on an admin rescan. Until the scan records its result, the skill's content is withheld from readers. A rescan first checks the fetched bytes against the baseline; if they changed, it records drift instead of scanning. An admin can release content whose scan failed after reviewing the findings (`POST /api/skills/{path}/release-reviewed`, with a reason that is recorded in the audit log); the release applies to that exact content only. See [Accept new content at the same URL](agent-skills-operational-guide.md#accept-new-content-at-the-same-url).

**Environment Variables for Skill Security Scanning:**
- `SKILL_SECURITY_SCAN_ENABLED=true` - Enable/disable skill security scanning (default: true)
- `SKILL_SECURITY_SCAN_ON_REGISTRATION=true` - Scan during registration (default: true)
- `SKILL_SECURITY_BLOCK_UNSAFE_SKILLS=true` - Auto-disable unsafe skills (default: true)
- `SKILL_SECURITY_ANALYZERS=static` - Comma-separated list of analyzers (default: static). The `llm` analyzer is currently unavailable; see [LLM Analyzer](#llm-analyzer).
- `SKILL_SECURITY_SCAN_TIMEOUT=120` - Scan timeout in seconds (default: 120)
- `SKILL_SECURITY_ADD_PENDING_TAG=true` - Add security-pending tag to unsafe skills (default: true)
- `SKILL_SECURITY_LLM_API_KEY=<key>` - API key for LLM analyzer (optional)
- `SKILL_SECURITY_VIRUSTOTAL_API_KEY=<key>` - API key for VirusTotal integration (optional)
- `SKILL_SECURITY_AI_DEFENSE_API_KEY=<key>` - API key for Cisco AI Defense (optional)

**Available Analyzers:**
- `static` - Static code analysis for common security patterns
- `behavioral` - Behavioral analysis of skill instructions
- `llm` - LLM-powered semantic analysis (requires API key)
- `virustotal` - VirusTotal URL reputation checking (requires API key)
- `ai-defense` - Cisco AI Defense cloud analysis (requires API key)
- `meta` - Meta-analyzer combining results from other analyzers

**Example: Registering a Skill with Security Scan**

Using the UI:
1. Navigate to Skills section in the dashboard
2. Click "Register Skill"
3. Enter the SKILL.md URL (e.g., `https://github.com/org/repo/blob/main/skills/pdf/SKILL.md`)
4. The skill is automatically scanned during registration
5. View scan results in the skill card's security shield icon

Using the CLI:
```bash
# Register skill with automatic security scan
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-register \
  --name pdf \
  --url "https://github.com/anthropics/skills/blob/main/skills/pdf/SKILL.md" \
  --description "Create and manipulate PDF documents" \
  --tags pdf,documents,conversion \
  --visibility public
```

### Manual On-Demand Skill Scans (API)

Administrators can trigger manual security scans for specific skills using CLI commands or the REST API.

#### Trigger Skill Security Scan (Admin Only)

**Endpoint:** `POST /api/skills/{path}/rescan`

**Description:** Initiates a new security scan for the specified skill and returns the results.

**Authentication:** JWT Bearer token or session cookie

**Authorization:** Requires admin privileges

**Example using CLI:**

```bash
# Trigger security scan for a specific skill
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-rescan --path pdf
```

**Example Output:**

```
Security scan completed for skill '/pdf':
  Status: SAFE
  Scan timestamp: 2026-02-20T10:30:00.000000Z
  Analyzers used: static

  Severity counts:
    Critical: 0
    High: 0
    Medium: 0
    Low: 0
```

**Example using curl:**

```bash
curl -X POST http://localhost/api/skills/pdf/rescan \
  -H "Authorization: Bearer $JWT_TOKEN"
```

#### Query Skill Scan Results

**Endpoint:** `GET /api/skills/{path}/security-scan`

**Description:** Retrieves the latest security scan results for a skill, including detailed threat analysis and findings.

**Authentication:** JWT Bearer token or session cookie

**Authorization:** Requires admin privileges or access to the skill

**Example using CLI:**

```bash
# Get security scan results
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-security-scan --path pdf

# Get results in JSON format
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-security-scan --path pdf --json
```

**Example Output:**

```json
{
  "skill_path": "/pdf",
  "skill_md_url": "https://github.com/anthropics/skills/blob/main/skills/pdf/SKILL.md",
  "scan_timestamp": "2026-02-20T10:30:00.000000Z",
  "is_safe": true,
  "critical_issues": 0,
  "high_severity": 0,
  "medium_severity": 0,
  "low_severity": 0,
  "analyzers_used": ["static"],
  "scan_failed": false
}
```

### Python Client Library for Skill Scanning

```python
from api.registry_client import RegistryClient

# Initialize client
client = RegistryClient(
    registry_url="http://localhost",
    token_file=".oauth-tokens/ingress.json"
)

# Trigger skill security scan
scan_result = client.rescan_skill(path="/pdf")
print(f"Scan Status: {'SAFE' if scan_result.is_safe else 'UNSAFE'}")
print(f"Critical Issues: {scan_result.critical_issues}")
print(f"Analyzers Used: {', '.join(scan_result.analyzers_used)}")

# Get skill scan results
results = client.get_skill_security_scan(path="/pdf")
print(f"Last Scan: {results.scan_timestamp}")
print(f"Is Safe: {results.is_safe}")
```

### What the Skill Scanner Detects

The Cisco AI Defense Skill Scanner analyzes SKILL.md files for various security threats:

1. **Prompt Injection Attempts** - Malicious instructions designed to manipulate AI behavior
2. **Command Injection Patterns** - Dangerous shell command patterns in skill instructions
3. **Data Exfiltration Risks** - Instructions that could leak sensitive information
4. **Privilege Escalation** - Instructions attempting to gain elevated permissions
5. **Social Engineering** - Deceptive patterns designed to trick users or AI systems
6. **Malicious URL References** - Links to known malicious domains
7. **Sensitive Data Handling** - Improper handling of credentials, tokens, or PII

### What Happens When a Skill Scan Fails

If the security scan detects critical or high severity vulnerabilities:

1. **Skill is Registered but Disabled** - The skill is added to the database but marked as `is_enabled=false`
2. **Security-Pending Tag** - The skill receives a `security-pending` tag to flag it for review
3. **Excluded from Discovery** - Disabled skills are not returned in skill discovery queries
4. **Shield Icon Indicator** - The skill card shows a red shield icon in the UI
5. **Detailed Report Available** - Click the shield icon to view detailed findings

Administrators must review the security scan results and remediate any issues before manually enabling the skill.

A scan that could not run at all is a separate case, governed by `SECURITY_BLOCK_ON_SCAN_FAILURE`. See [When the Scan Could Not Run at All](#when-the-scan-could-not-run-at-all); the setting is shared across servers, agents and skills.

## Periodic Registry Scans

Beyond initial registration security checks, the registry supports comprehensive periodic scans of all enabled servers. This ongoing monitoring detects newly discovered vulnerabilities and ensures continued security compliance.

### Command to Run Periodic Scans

```bash
cd /home/ubuntu/repos/mcp-gateway-registry
uv run cli/scan_all_servers.py --base-url https://mcpgateway.example.com
```

**Command Options:**

```bash
# Scan with default YARA analyzer
uv run cli/scan_all_servers.py --base-url https://mcpgateway.example.com

# Scan with both YARA and LLM analyzers (requires API key in .env)
uv run cli/scan_all_servers.py --base-url https://mcpgateway.example.com --analyzers yara,llm

# Specify custom output directory
uv run cli/scan_all_servers.py --base-url https://mcpgateway.example.com --output-dir custom_scans
```

### Generated Report

The periodic scan generates a comprehensive markdown report that provides an executive summary and detailed vulnerability breakdown for each server in the registry.

**Report Locations:**
- **Latest Report:** `security_scans/scan_report.md` (always current)
- **Archived Reports:** `security_scans/reports/scan_report_YYYYMMDD_HHMMSS.md` (timestamped history)

For a complete example of the report format and structure, see [scan_report_example.md](scan_report_example.md).

### Report Contents

The generated security report includes:

1. **Executive Summary**
   - Total servers scanned
   - Pass/fail statistics
   - Overall security posture metrics

2. **Aggregate Vulnerability Statistics**
   - Total count by severity level (Critical, High, Medium, Low)
   - Trend analysis across multiple scans

3. **Per-Server Vulnerability Breakdown**
   - Individual server security status
   - Severity distribution per server
   - Scan timestamp and analyzer information

4. **Detailed Findings for Vulnerable Tools**
   - Specific tool names and descriptions
   - Threat categories and taxonomy
   - AI Security Framework (AITech) classification
   - Remediation guidance

**Example Report Summary:**

---

# MCP Server Security Scan Report

**Scan Date:** 2025-10-21 23:50:03 UTC
**Analyzers Used:** yara

## Executive Summary

- **Total Servers Scanned:** 6
- **Passed:** 2 (33.3%)
- **Failed:** 4 (66.7%)

### Aggregate Vulnerability Statistics

| Severity | Count |
|----------|-------|
| Critical | 0 |
| High | 3 |
| Medium | 0 |
| Low | 0 |

---

These reports enable security teams to track vulnerability trends, prioritize remediation efforts, and maintain compliance with organizational security policies.

## Analyzers

The MCP Scanner supports two analyzer types, each with distinct capabilities and use cases:

### YARA Analyzer

**Type:** Pattern-based detection
**Speed:** Fast (seconds per server)
**API Key Required:** No
**Best For:** Known threat patterns, common vulnerabilities

The YARA analyzer uses signature-based detection rules to identify known security threats including:
- SQL injection patterns
- Command injection vulnerabilities
- Cross-site scripting (XSS) vectors
- Path traversal attempts
- Hardcoded credentials
- Malicious code patterns

YARA scanning is ideal for automated workflows and continuous integration pipelines due to its speed and zero-configuration requirements.

### LLM Analyzer

> **Currently unavailable.** The `llm` analyzer needs the LiteLLM library, which the registry no longer installs (issue #1826). A scan configured with `llm` in `SECURITY_ANALYZERS`, `AGENT_SECURITY_ANALYZERS` or `SKILL_SECURITY_ANALYZERS` fails before the scanner starts, the entity is recorded as unsafe, and the registry prints a warning at startup naming the setting. Use `yara` (MCP servers), `yara,spec` (agents) or `static` (skills). The analyzer returns once `cisco-ai-mcp-scanner` makes LiteLLM an optional dependency ([mcp-scanner#285](https://github.com/cisco-ai-defense/mcp-scanner/issues/285)); the YARA, spec, heuristic, endpoint, static and behavioral analyzers are unaffected.

**Type:** AI-powered semantic analysis
**Speed:** Slower (requires API calls)
**API Key Required:** Yes (OpenAI-compatible API)
**Best For:** Sophisticated threats, zero-day vulnerabilities, context-aware analysis

The LLM analyzer uses large language models to perform deep semantic analysis of tool code and descriptions. It can detect:
- Subtle logic vulnerabilities
- Context-dependent security issues
- Novel attack patterns
- Business logic flaws
- Privacy concerns in data handling

LLM scanning is recommended for high-value or high-risk MCP servers where comprehensive security analysis justifies the additional time and API costs.

### Analyzer Comparison

| Feature | YARA | LLM | Both |
|---------|------|-----|------|
| **Speed** | Fast (seconds) | Slower (minutes) | Slower |
| **API Key** | Not required | Required | Required |
| **Detection Type** | Pattern-based | Semantic analysis | Comprehensive |
| **False Positives** | Low | Medium | Low |
| **Coverage** | Known threats | Known + novel threats | Maximum |
| **Use Case** | Automated scans, CI/CD | Critical servers, deep analysis | High-security environments |

### Configuring LLM Analyzer

To use the LLM analyzer, set the API key in your `.env` file:

```bash
# Add to .env file
MCP_SCANNER_LLM_API_KEY=sk-your-openai-api-key
```

**Using Both Analyzers:**

```bash
# During server addition: set SECURITY_ANALYZERS=yara,llm on the registry, then register
uv run python api/registry_management.py --registry-url http://localhost --token-file .token register --config config.json

# During periodic scans
uv run cli/scan_all_servers.py --base-url https://mcpgateway.example.com --analyzers yara,llm
```

### Recommendation

- **Default (YARA only):** Suitable for most use cases, provides fast scanning with no API costs
- **Add LLM:** For critical production servers, sensitive data environments, or when unknown threats are a concern
- **Both analyzers:** Recommended for maximum security coverage in high-stakes deployments

The combination of both analyzers provides defense-in-depth, with YARA catching known threats quickly and LLM performing deeper analysis for sophisticated attacks.

## Prerequisites

### Set LLM API Key (Optional)

Only required if using the LLM analyzer:

```bash
# Add to .env file (recommended)
echo "MCP_SCANNER_LLM_API_KEY=sk-your-api-key" >> .env
```

## Troubleshooting

### API Key Issues

If you see errors about missing API keys when using the LLM analyzer:

```bash
# Verify the key is set
echo $MCP_SCANNER_LLM_API_KEY

# Add to .env file
echo "MCP_SCANNER_LLM_API_KEY=sk-your-key" >> .env
```

Note: The scanner uses `MCP_SCANNER_LLM_API_KEY`, not `OPENAI_API_KEY`.

### Permission Issues

Ensure the `security_scans/` directory is writable:

```bash
mkdir -p security_scans
chmod 755 security_scans
```

## Additional Resources

### Documentation
- **Cisco AI Defence MCP Scanner:** https://github.com/cisco-ai-defense/mcp-scanner
- **Cisco AI Defence A2A Scanner:** https://github.com/cisco-ai-defense/a2a-scanner
- **Cisco AI Defense Skill Scanner:** https://github.com/cisco-ai-defense/cisco-ai-skill-scanner
- **Example Report:** [scan_report_example.md](scan_report_example.md)

### CLI Tools
- **Registry Management CLI:** `api/registry_management.py` - Main CLI for server and agent registration with security scanning
- **Periodic Scan Script:** `cli/scan_all_servers.py` - Comprehensive registry-wide security audits for MCP servers

### MCP Server API Endpoints
- **Trigger Server Scan:** `POST /api/servers/{path}/rescan` - Admin-only manual security scan for MCP servers
- **Query Server Results:** `GET /api/servers/{path}/security-scan` - Retrieve MCP server scan results
- **Block/Unblock One Tool (API):** `POST /api/servers/toggle-tool/{path}` - Bearer-token route used by the CLI and Python client
- **Block/Unblock One Tool (UI):** `POST /api/toggle-tool/{path}` - Session-authenticated route used by the registry UI

### A2A Agent API Endpoints
- **Trigger Agent Scan:** `POST /api/agents/{path}/rescan` - Admin-only manual security scan for A2A agents
- **Query Agent Results:** `GET /api/agents/{path}/security-scan` - Retrieve A2A agent scan results (file system access recommended)

### Agent Skills API Endpoints
- **Trigger Skill Scan:** `POST /api/skills/{path}/rescan` - Admin-only manual security scan for Agent Skills
- **Query Skill Results:** `GET /api/skills/{path}/security-scan` - Retrieve Agent Skills scan results

### Registry Management CLI Commands

#### MCP Server Security Commands
```bash
# Trigger server security scan
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost rescan --path /server-path

# Get server scan results
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost security-scan --path /server-path

# Block one tool, leaving the server and its other tools working
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost toggle-tool --path /server-path \
  --tool some_tool --enabled false

# Unblock it (recorded as an admin decision, so a later rescan will not undo it)
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost toggle-tool --path /server-path \
  --tool some_tool --enabled true
```

#### A2A Agent Security Commands
```bash
# Trigger agent security scan
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-rescan --path /agent-path

# Get agent scan results (with JSON output)
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost agent-rescan --path /agent-path --json
```

#### Agent Skills Security Commands
```bash
# Trigger skill security scan
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-rescan --path skill-path

# Get skill scan results
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-security-scan --path skill-path

# Get skill scan results (with JSON output)
uv run python api/registry_management.py --token-file .oauth-tokens/ingress.json \
  --registry-url http://localhost skill-security-scan --path skill-path --json
```

### Python Client
- **Registry Client:** `api/registry_client.py` - Python library with security scanning methods:
  - `rescan_server(path)` - Trigger MCP server security scan
  - `get_security_scan(path)` - Get MCP server scan results
  - `rescan_agent(path)` - Trigger A2A agent security scan
  - `get_agent_security_scan(path)` - Get A2A agent scan results
  - `rescan_skill(path)` - Trigger Agent Skill security scan
  - `get_skill_security_scan(path)` - Get Agent Skill scan results
