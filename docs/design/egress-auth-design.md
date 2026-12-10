# Egress Authentication Design (Per-User Credentials to Third-Party MCP Servers)

How the MCP Gateway lets a user reach an authentication-protected ("auth-based") third-party MCP server — GitHub, Slack, Atlassian, etc. — **as themselves**, without the coding assistant ever handling the third-party token.

- Status of the modes: **`none` (no egress auth), `vault-oauth` (3LO), `token-exchange` (OBO), and `vault-pat` (PAT) are implemented today** (OBO via Microsoft Entra `jwt-bearer` and Keycloak RFC 8693 token exchange). Keycloak OBO needs operator setup on every shipped deployment surface before it works; see [the Keycloak prerequisites](#keycloak-self-hosted-as-the-obo-identity-provider). The **static operator upstream auth headers** capability that the old `custom-header` placeholder anticipated is now **implemented** for the generic proxy: values are encrypted at rest and vended registry -> auth-server (see the modes table and the [gateway generic proxy design](gateway-generic-proxy.md)).
- Authoritative implementation references: `registry/egress_auth/`, `registry/secrets/`, `registry/api/egress_auth_routes.py`, `auth_server/server.py` (`mcp_proxy`, `_vend_egress_token`, `_forward_headers`, `_merge_generic_upstream_headers`, `_assert_generic_authorization_not_gateway_cred`).

---

## First principle: client auth headers are INGRESS-only

Everything below rests on one rule. Every auth header a client sends (`Authorization`, `X-Authorization`, `Cookie`) is an **ingress** credential: it authenticates the caller **to the gateway** and is **stripped on the egress hop** — it is never forwarded to an upstream MCP server. A coding assistant only ever holds its gateway ingress token; it never holds an upstream credential.

The upstream credential (when the server needs one) is supplied **by the gateway**, from the egress vault — never by relaying a client header. This is what makes "no third-party token on the laptop" true by construction.

**Exception 1 — the internal relay.** The gateway's own built-in, same-trust-domain registry-tools server (`airegistry-tools`, proxied to the bundled mcpgw). A hardcoded, non-configurable constant (`_INTERNAL_INGRESS_RELAY_SERVERS` in `auth_server/server.py`) relays the ingress `Authorization` to it (never `X-Authorization`/`Cookie`). This is internal plumbing, not a user-facing relay feature — a server registrant cannot enable it.

**Exception 2 — the per-header `overridable` caller-passthrough slot (generic proxy).** A proxied entity's operator may mark an individual static upstream header `overridable`, which turns a specific, named header into a sanctioned caller-passthrough slot on the generic hop. This is deliberately narrow and fail-closed: only the exact names the operator opted in (`custom_header_overridable_names`) survive, reserved gateway/ingress names can never be opted in (`RESERVED_CUSTOM_HEADER_NAMES`), and the one high-risk name that *is* allowed — `Authorization` — is additionally guarded by an A2A-parity equal-token check (`_assert_generic_authorization_not_gateway_cred`) that 401s if the outbound `Authorization` equals the caller's gateway credential. See [Caller header passthrough](#caller-header-passthrough-the-second-ingress-exception) below. Unlike Exception 1 this *is* operator-configurable per entity, but only for entities served through the generic proxy, and only for the explicitly enumerated header names.

---

## The core idea (in one paragraph)

The user's OAuth to the third party happens **out of band** from the coding-assistant ↔ gateway interaction. The gateway UI provides an easy way to start the OAuth flow with the third-party ("auth-based") MCP server. The thing that **links the gateway to the third-party MCP server is the redirect URL** you configure when creating the OAuth app on the third-party side (`https://<gateway>/oauth2/egress/callback`). When the user completes the OAuth flow, the third party sends the authorization code to the gateway **because that callback URL is registered in the OAuth app** — the gateway exchanges it for a token and stores that token in a secrets vault, keyed by a **4-tuple** `(auth_method, user_id, provider, server_path)`. Later, when the user (through their coding assistant) calls that MCP server, the assistant only presents its **ingress token** (obtained via DCR today; CIMD in the future). The gateway validates the ingress token, looks up the vault for a token matching this user + this server (the 4-tuple), and if present **injects it as the `Authorization` header** on the outbound request to the third-party MCP server. Everything just works, and **the third-party token is never stored on the user's laptop.**

---

## Block diagram

```mermaid
flowchart TB
    subgraph laptop["User's laptop"]
        CA["Coding assistant<br/>(Claude Code / Codex)<br/>holds only the INGRESS token"]
        BR["Browser<br/>(out-of-band OAuth)"]
    end

    subgraph gw["MCP Gateway & Registry"]
        UI["Registry UI<br/>Connected Accounts<br/>(starts OAuth)"]
        NGINX["nginx<br/>(ingress auth_request)"]
        AS["auth-server<br/>mcp_proxy hop<br/>(validate ingress, vend, inject)"]
        REG["registry<br/>egress_auth service<br/>+ /internal/egress-token vend"]
        VAULT[("Secrets vault<br/>OpenBao / AWS Secrets Manager<br/>key = 4-tuple")]
    end

    subgraph tp["Third-party SaaS"]
        IDP["Provider IdP<br/>(GitHub/Slack/Atlassian OAuth)"]
        MCP["Third-party MCP server<br/>(api.githubcopilot.com, mcp.slack.com, ...)"]
    end

    BR -- "1. consent (out of band)" --> IDP
    IDP -- "2. code -> registered<br/>redirect_uri" --> REG
    REG -- "3. exchange code, store token" --> VAULT

    CA -- "4. tool call + ingress token" --> NGINX
    NGINX -- "auth_request /validate" --> AS
    AS -- "5. vend (4-tuple)" --> REG
    REG -- "read token" --> VAULT
    AS -- "6. inject Authorization: Bearer [vaulted]" --> MCP

    UI -. "starts the flow" .-> BR
```

Key properties visible in the diagram:

- The **redirect URL** (`/oauth2/egress/callback`) is the only link between the gateway and the provider IdP — it is what causes the code (and thus the token) to land at the gateway rather than the laptop.
- The **coding assistant only ever holds the ingress token** (its credential to the gateway). It never sees the third-party token.
- The **vault is the single source of truth** for third-party tokens, addressed by the 4-tuple.

---

## The vault key: a 4-tuple

Every stored third-party token is addressed by `(auth_method, user_id, provider, server_path)` (`registry/egress_auth/schemas.py`, `registry/secrets/openbao/store.py`). In the OpenBao KV v2 backend the path is (each segment base64url-encoded so it is path-safe):

```
{mount}/data/{prefix}/{enc(auth_method)}/{enc(user_id)}/{enc(provider)}/{enc(server_path)}
```

| Segment | Meaning | Example |
|---------|---------|---------|
| `auth_method` | The canonical ingress auth method the user logged in with | `oauth2` |
| `user_id` | The verified user's canonical OIDC `sub` (from the signed ingress claims; falls back to username for non-OIDC callers) | `00000000-0000-0000-0000-000000000000` |
| `provider` | The egress OAuth provider | `github` / `slack` / `atlassian` / `custom` |
| `server_path` | The registered MCP server path | `/slack` |

The stored payload (`StoredToken`) holds `access_token`, optional `refresh_token`, `expires_at`, `status`, and timestamps — the vault read returns everything needed to decide vend-vs-refresh. **There is no companion app-DB row; the vault is the only place token state lives.**

The payload also carries a **write-time destination binding**: `client_id` (the provider app it was minted under),
`bound_upstreams` (the exact outbound URLs registered for the server's active and linked versions when the user approved
the credential), and `bound_token_url` (the OAuth token endpoint). For OAuth consent, both are snapshot into the signed
consent `state` when consent **begins**, and the callback binds the credential to that snapshot rather than re-reading
the server: a version added or an endpoint repointed while the user is at the provider is never approved, and a callback
whose live token endpoint differs from the snapshot is refused before the code is exchanged. A PAT submission snapshots
at submit time. A newly added or retargeted URL, including a different path on the same origin, requires fresh consent
or PAT submission; older origin-only entries match only an identical bare-origin URL. Approvals are keyed on the URL,
not on a version document ID, so promoting a version (which swaps the active and inactive document IDs without sending
anything anywhere new) does not revoke them. The vend resolves the selected version from the signed internal token,
requires the signed upstream to be that version's exact registered URL, and requires that URL to be in the binding; the
binding check runs on **every** vault read on the vend path, including each re-read inside the refresh single-flight, so
a credential replaced by a concurrent re-consent is never used or refreshed against the original request's destination.
The live server record alone cannot protect against an operator edit that moves both the route and the signed
destination together. See `registry/egress_auth/upstream_binding.py`.

Because the key includes `user_id`, one user can never vend another user's token — the identity comes from the **verified** signed internal-hop claims, not a forgeable header.

---

## Setup sequence (one-time, per user, out of band)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Registry UI<br/>(Connected Accounts)
    participant REG as registry<br/>(egress_auth)
    participant IDP as Provider IdP
    participant VAULT as Secrets vault

    Note over User,UI: Operator has already registered the server and set<br/>egress OAuth (provider, client_id/secret, scopes).<br/>The gateway callback URL is registered in the provider's OAuth app.

    User->>UI: Select the auth-based server and click Connect
    UI->>REG: build consent URL (PKCE, signed state)
    REG-->>User: redirect to provider authorize URL
    User->>IDP: log in + approve (out of band, in browser)
    IDP-->>REG: redirect to /oauth2/egress/callback?code&state
    Note over REG: the code lands at the GATEWAY because the<br/>callback URL is registered in the OAuth app
    REG->>IDP: exchange code (+ client_secret) for tokens
    IDP-->>REG: access_token (+ refresh_token)
    REG->>VAULT: store StoredToken at 4-tuple key
    REG-->>User: Connected — token vaulted, laptop holds nothing
```

The consent `state` is AEAD-encrypted and session-bound (anti-phishing): the callback verifies the opener is the same user who started the flow, so a stolen consent URL opened by someone else cannot bind a token to the wrong account.

---

## Runtime sequence (every tool call)

```mermaid
sequenceDiagram
    autonumber
    participant CA as Coding assistant
    participant NGINX as nginx
    participant AS as auth-server<br/>(mcp_proxy)
    participant REG as registry<br/>(/internal/egress-token)
    participant VAULT as Secrets vault
    participant MCP as Third-party MCP server

    CA->>NGINX: tools/call + INGRESS token (DCR-issued)
    NGINX->>AS: auth_request /validate
    AS-->>NGINX: 200 + signed X-Internal-Token (subject = user)
    NGINX->>AS: proxy_pass /mcp-proxy/{server}
    AS->>REG: POST /internal/egress-token (server_path)<br/>+ signed internal token
    REG->>VAULT: read token for 4-tuple (auth_method,user,provider,server)
    alt token present (HIT)
        VAULT-->>REG: StoredToken (refresh if near expiry)
        REG-->>AS: access_token
        AS->>MCP: forward request, Authorization: Bearer [vaulted token]
        MCP-->>AS: result
        AS-->>CA: result
    else no token (MISS)
        REG-->>AS: consent_required + connect URL
        AS-->>CA: nudge: connect via the Connected Accounts page
    end
```

What each hop guarantees:

- **`/validate`** binds the verified `subject` (user identity) into a signed `X-Internal-Token`. `mcp_proxy` reads identity from these verified claims, not from forgeable inbound headers (internal-hop hardening).
- **`/internal/egress-token`** (registry) is guarded by internal auth, re-checks the server is `egress_auth_mode == oauth_user`, and returns the access token only (never the refresh token). Lazy refresh + cross-replica single-flight happen here.
- **Injection** happens last in `mcp_proxy`: the user's own gateway credentials/identity headers are stripped and replaced with `Authorization: Bearer <vaulted third-party token>`. The token never transits the coding assistant.

### Virtual MCP server backends

Virtual aggregation keeps the same per-user, per-registered-server vault key. The client first passes the virtual server's ingress authorization. Lua resolves an alias to its backend path and original tool name, then explicitly checks that the same caller has that backing server's method/tool grant. Only a successful backing check yields a signed, backend/upstream-bound `X-Internal-Token`; Lua then sends the rewritten request to that backend's internal `/mcp-proxy/<backend-path>/` hop. The vend uses the resolved backing path (for example `/mcp-jira`, not `/virtual/work-tools`) and the verified user's vault identity, so two backing servers cannot swap credentials. A virtual-only grant or an unconnected PAT/OAuth account cannot produce a credentialed upstream call.

The caller's gateway `Authorization`, `X-Authorization`, cookie, and internal hop token never reach the third-party backend. Auth-server removes ingress headers and injects only the backend's own vaulted credential. Plain backends retain their direct virtual dispatch path with the same gateway-credential stripping, and both backing types require the extra grant. A successful stateless backend `initialize` is remembered without inventing an `Mcp-Session-Id`, while egress-backed `tools/list` is fetched per request so user-specific consent and discovery are not served from a shared cache.

---

## Why this is simple and safe

- **Out-of-band OAuth.** The consent dance is entirely separate from the assistant ↔ gateway traffic; the assistant is never part of the third-party OAuth. It only does its own ingress auth (DCR today, CIMD in future).
- **The redirect URL is the link.** Registering `https://<gateway>/oauth2/egress/callback` in the provider's OAuth app is what routes the token to the gateway instead of the laptop. No token ever lands on the user's machine.
- **The 4-tuple keeps it per-user and per-server.** A vault lookup that includes the verified user identity means users can only ever use their own tokens, and only for the servers they connected.
- **The vault is the single source of truth.** Tokens live only in OpenBao / AWS Secrets Manager; there is no copy in the app DB and none on the client.

### Why this matters for enterprise security & governance

The gateway **owns the authentication to every third-party MCP server**, which turns a sprawl of per-laptop credentials and outbound connections into a single, governable choke point:

- **No third-party tokens on user machines.** The token exists only in the vault and is injected server-side. A lost/compromised laptop leaks no third-party credentials; offboarding a user is a vault delete, not a hunt across devices.
- **Clients need connectivity only to the gateway, not to each MCP server.** All egress to GitHub/Slack/Atlassian/etc. originates from the gateway. In an enterprise you can put the gateway in a controlled network zone with the only sanctioned outbound path, instead of allowing every developer machine to reach every SaaS endpoint directly.
- **One place to enforce and observe.** Access control (which user may reach which server), credential rotation/revocation, per-call audit logging, and network egress policy are all applied at the gateway — centrally — rather than replicated and hoped-for on each client.

---

## The internal relay: airegistry-tools -> registry API (sequence)

The one exception to "client auth headers are stripped on egress." `airegistry-tools` is the gateway's own bundled registry-tools MCP server (the `mcpgw` service). It is same-trust-domain, so a hardcoded constant (`_INTERNAL_INGRESS_RELAY_SERVERS = {"airegistry-tools"}` in `auth_server/server.py`) relays the ingress `Authorization` to it (never `X-Authorization`/`Cookie`). The mcpgw server then needs to call the **registry API** (list/search servers, agents, skills) — and it chooses which credential to present for that call, NOT the relayed one by default.

Key point: the relayed ingress `Authorization` lets mcpgw's FastMCP front door admit the MCP call when it is configured to validate a bearer (`OIDC_ENABLED=true`). For its OUTBOUND registry API calls, mcpgw's `_get_registry_headers` picks a credential by priority — static `REGISTRY_API_TOKEN`, else its own M2M token, else (fallback) the caller's bearer. So in the common deployment mcpgw reaches the registry as **itself** (M2M), not by forwarding the user's token again.

```mermaid
sequenceDiagram
    autonumber
    participant CA as Coding assistant
    participant NGINX as nginx
    participant AS as auth-server (mcp_proxy)
    participant MCPGW as mcpgw (airegistry-tools upstream)
    participant REG as registry API

    CA->>NGINX: tools/call on /airegistry-tools/mcp with ingress Authorization bearer
    NGINX->>AS: auth_request /validate
    AS-->>NGINX: 200 plus signed X-Internal-Token (server claim is airegistry-tools)
    NGINX->>AS: proxy_pass /mcp-proxy/airegistry-tools/

    Note over AS: relay decision: the server claim is in the internal relay set,<br/>so relay_authorization is true
    Note over AS: _forward_headers KEEPS Authorization and always STRIPS<br/>X-Authorization and Cookie

    AS->>MCPGW: forward request with ingress Authorization bearer
    Note over MCPGW: FastMCP front door admits the call.<br/>When OIDC is enabled it validates this bearer<br/>(same Keycloak realm as the gateway).

    MCPGW->>MCPGW: _get_registry_headers picks the credential for the registry call<br/>1. REGISTRY_API_TOKEN if set, 2. else its own M2M token, 3. else the caller bearer
    MCPGW->>NGINX: GET /api registry call with the chosen credential
    NGINX->>AS: auth_request /validate for that credential
    AS-->>NGINX: 200 plus identity
    NGINX->>REG: proxy_pass /api
    REG-->>MCPGW: servers, agents, skills JSON
    MCPGW-->>AS: MCP tool result
    AS-->>CA: result
```

What this shows:

- **The relayed `Authorization` is only for reaching mcpgw's front door** (the internal same-trust hop). It is NOT forwarded onward to any third party.
- **mcpgw calls the registry API as itself** (M2M) in the standard deployment, so the user's token is not chained through a second time; `REGISTRY_API_TOKEN` overrides that if an operator sets it. The caller-bearer fallback only applies when neither is configured.
- **`X-Authorization` and `Cookie` are stripped even on this relay path** — only `Authorization` is relayed, and only for this one hardcoded internal server.

### Operational note: SSRF guard and internal MCP hosts

The registry's outbound SSRF guard (`registry/utils/url_guard.py`, `PROXY_PROFILE`) fails closed on any `proxy_pass_url` that resolves to a **private/internal IP** — which every in-cluster MCP server does (Docker Compose service names, ECS Service Connect aliases, Kubernetes service names all resolve to private addresses). Without an allowlist entry the server's **health check** returns `UNHEALTHY_URL_BLOCKED`, even though the server itself is fine.

`mcpgw-server` (the backend for the built-in `airegistry-tools`) is trusted by default via a small hardcoded set (`_BUILTIN_PROXY_ALLOWED_HOSTS` in `url_guard.py`), so the bundled registry-tools server stays healthy with no configuration.

**If you add more internal, same-cluster MCP servers** (another first-party server reached over a private hostname, e.g. an additional `*-server` service on ECS/EKS/Compose), you must opt each one into the SSRF guard or it will show Unhealthy. Do this with the operator allowlist settings (these are UNIONED with the built-in set, never replace it):

- `SSRF_ALLOWED_HOSTS` — comma-separated internal hostnames, e.g. `SSRF_ALLOWED_HOSTS=my-other-server,another-mcp-server`.
- `SSRF_ALLOWED_CIDRS` — comma-separated private CIDR ranges when you prefer to trust a whole internal subnet, e.g. `SSRF_ALLOWED_CIDRS=10.0.0.0/8`. Useful on ECS/EKS where the task/pod subnet is stable.

Wire the chosen value on the **registry** container across your deployment surface (`.env` / `docker-compose*.yml`, the registry Helm values, or the Terraform/ECS registry env block). Public-internet MCP upstreams (e.g. `https://mcp.slack.com`) need no allowlisting — they resolve to public IPs and pass the guard. The cloud metadata endpoint (`169.254.169.254`) is never allowlistable, regardless of these settings.

---

## The egress modes

`egress_auth_mode` on the server entry selects how the gateway obtains the outbound credential for the **MCP** egress hop. Today the **no-auth**, **vault-OAuth (3LO)**, **token-exchange (OBO)**, and **vault-PAT** paths are implemented. The old **custom-header** *egress-mode* idea has since shipped in a different, operator-scoped shape — **static upstream auth headers on the generic proxy** (see below and [gateway generic proxy](gateway-generic-proxy.md)) — rather than as a per-user `egress_auth_mode`.

| Mode | Vault used? | How the egress credential is obtained | Status |
|------|-------------|----------------------------------------|--------|
| **`none` (no egress auth)** | No | The server needs no upstream credential. All client auth headers are stripped on egress; nothing is injected. The default for every server. | **Implemented** (`egress_auth_mode = "none"`) |
| **`vault-oauth` (3LO)** | Yes | User completes provider OAuth (3LO) out of band; the gateway vaults the per-user token and injects it. This document's main flow. | **Implemented** (`egress_auth_mode = "oauth_user"`) |
| **`token-exchange` (OBO)** | No | For same-trust-domain backends, the gateway exchanges the user's ingress token for a backend-audience token (Entra `jwt-bearer` / Keycloak RFC 8693). `sub` preserved; nothing stored. | **Implemented** (`egress_auth_mode = "obo_exchange"`; Entra `jwt-bearer` and Keycloak RFC 8693). Keycloak needs the operator setup in the Keycloak prerequisites below on every shipped surface. |
| **`vault-pat` (PAT)** | Yes | A per-user static Personal Access Token / API key is stored in the vault (bounded TTL) and injected into the same header the server's backend auth uses. No OAuth dance. Admin seed-on-behalf supported. | **Implemented** (`egress_auth_mode = "pat"`) |
| **static upstream auth headers** (generic proxy) | No (SECRET_KEY Fernet at rest) | The **operator** specifies static header **name(s) + value(s)** on a proxied entity; values are encrypted at rest and vended registry -> auth-server, then injected on the generic egress hop. Operator-scoped (not per-user), independent of the egress vault. Supersedes the old per-user `custom-header` idea. | **Implemented** (generic proxy; see below) |

> **Internal relay (not a configurable mode).** The built-in `airegistry-tools` server receives the relayed ingress `Authorization` via a hardcoded constant (see "First principle" above). It is not an `egress_auth_mode` value and is not selectable per server — external servers that need an upstream credential use the vault modes above.

### `none` (no egress auth) — implemented

The default. The server needs no upstream credential (or it is a public endpoint). On egress the client's ingress auth headers are stripped (`_forward_headers`) and nothing is injected. Most registered servers are `none`.

### `vault-oauth` (3LO) — implemented

The flow described throughout this document. `egress_auth_mode = "oauth_user"` on the server, `egress_oauth` holds the provider config (client_id, encrypted client_secret, scopes). See [Per-User Egress Credential Vault](../egress-credential-vault.md) and the FAQ [Registering third-party MCP servers](../faq/registering-third-party-mcp-servers.md).

### `token-exchange` (OBO) — implemented

`egress_auth_mode = "obo_exchange"`. When the gateway IdP and the backend share a trust domain (e.g. M365 in the same Entra tenant), the gateway exchanges the user's verified ingress token for a token scoped to the backend's audience and injects that. `sub` is carried cryptographically across the exchange; **no vault, no refresh loop, nothing stored per user.** It fails closed: the ingress token is stripped and, on exchange failure, an error is returned — the ingress token is never relayed and there is no app-only (client-credentials) fallback that would drop the user identity. Its reach is limited to same-trust-domain backends — public SaaS (GitHub/Slack) does not federate with the gateway IdP, so those use `vault-oauth` instead.

Provider support: **Microsoft Entra `jwt-bearer`** (the ingress token is the assertion, requesting the backend app audience), **Keycloak RFC 8693 token exchange** (the ingress token is the subject token, the backend client is the audience) and **RFC 8693 token exchange at a generic OIDC provider** (`AUTH_PROVIDER=oidc`; see below) are implemented. The exchange reuses the auth-server's configured IdP token endpoint and client credentials, runs on the async egress path, and logs no token material. Implementation: `auth_server/egress_obo.py` (`obo_exchange`) and the `mcp_proxy` egress hop in `auth_server/server.py`.

#### Keycloak (self-hosted) as the OBO identity provider

Keycloak is supported for OBO via RFC 8693 token exchange: the gateway posts `grant_type=urn:ietf:params:oauth:grant-type:token-exchange` with the user's ingress token as `subject_token` (`subject_token_type=…:access_token`), the target MCP server's **bare Keycloak client id** as `audience`, its own `client_id`/`client_secret`, a pinned `requested_token_type=…:access_token`, and `scope` only when the server entry configures explicit scopes. The Keycloak side must permit the gateway client to exchange to the target audience. When Keycloak answers `access_denied`, the caller gets a configuration error and the auth-server log names the remedy for both legacy and standard exchange. Before forwarding the token Keycloak returns, the gateway verifies its realm JWKS signature, issuer, expiry and target audience, and checks that its `sub` equals the subject token's `sub`. It refuses the token if the gateway itself would accept it (see the audience prerequisite below). The version differences behind these choices are in [Keycloak token-exchange behavior by version](#keycloak-token-exchange-behavior-by-version).

Prerequisites for a **self-hosted / in-cluster** Keycloak:

- **Name the Keycloak host in `EGRESS_OAUTH_TRUSTED_IDP_HOSTS` on the auth-server.** The token POST carries the gateway's client secret and the user's token, so it goes through the credentialed-OAuth SSRF profile (`CREDENTIALED_OAUTH_PROFILE`), which allows only public token endpoints by default and deliberately does not inherit `SSRF_ALLOWED_HOSTS` / `SSRF_ALLOWED_CIDRS`. A private-address Keycloak is rejected with `IdP token endpoint blocked by security policy` until its exact hostname is listed. See `EGRESS_OAUTH_TRUSTED_IDP_HOSTS` in [the parameter reference](../unified-parameter-reference.md).
- **TLS is required.** `CREDENTIALED_OAUTH_PROFILE` sets `require_https=True`; trusted-host naming relaxes the public-address requirement, not TLS. The shipped in-cluster default (`KEYCLOAK_URL=http://keycloak:8080`) therefore cannot serve OBO until Keycloak is fronted with `https://`. An internal CA works, but there is no application-level CA-bundle setting for this hop today (`KEYCLOAK_CA_BUNDLE` is consumed by nginx only). The auth-server verifies TLS against the certifi bundle: its httpx clients, including this token POST, read `SSL_CERT_FILE`, and the Keycloak provider's `requests` calls to `KEYCLOAK_URL` (JWKS, token, userinfo) read `REQUESTS_CA_BUNDLE`. Each variable **replaces** the certifi bundle rather than extending it, so point both at one combined file holding the public roots plus the internal CA; a file with only the internal CA breaks every public TLS call the process makes. In-cluster **non-TLS** OBO is intentionally unsupported; an explicit, operator-gated override is a possible future extension, out of scope for the current implementation.
- **The subject token's issuer must match the host the exchange is sent to.** When Keycloak derives its hostname from each request (development mode, or `hostname-strict=false`), it rejects the subject token if its `iss` does not match the realm URL of the host that receives the exchange (observed with legacy exchange: a token issued via `localhost` is refused through the `keycloak` host). Pin `KC_HOSTNAME` to a full URL (scheme, host and port) so every token carries one issuer, or send the exchange to the same host that issued the user's token.
- **Keep gateway audiences out of the exchanged token.** Keycloak has two token-exchange implementations. Legacy exchange (V1, the `token-exchange` feature) is the only one up to 26.1 and remains a preview on 26.2+, where it still serves a request whenever it is enabled and the gateway client's *Standard token exchange* switch is off (the default). Granting a legacy exchange to another client also needs fine-grained admin permissions: enable the `admin-fine-grained-authz` feature alongside `token-exchange` (version 1 on 26.2+). This is not limited to 26.2+. In the Keycloak 25.0.6 source, the token-exchange permission check finds no permissions store unless that feature is on, so every exchange to another client gets `access_denied`. The shipped compose files set only `token-exchange,admin-api`, so this is an operator step there too. It mints the token with the audience client's default client scopes and only adds the requested audience, so the token inherits every audience those scopes add. The realm set up by `keycloak/setup/init-keycloak.sh` attaches an `mcp-gateway` audience mapper to the `basic` scope, which every client carries, so a legacy-exchanged token would also be a valid credential for this gateway, and the upstream could replay it as the user. The gateway therefore refuses, with a configuration error, any exchanged token whose `aud` contains an audience it accepts (`mcp-gateway`, the web or the M2M client id). With the shipped realm this applies to the compose and Terraform surfaces (Keycloak 25.0) and, by default, to the CDK surface (Keycloak 26.2.4 with `token-exchange` enabled). OBO works there once one of these is done:
  - **Use standard token exchange** (Keycloak 26.2+; the Helm surface's 26.3.3 has it on by default). Three things must hold. Turn on *Standard token exchange* for the gateway client. The gateway client must be in the subject token's `aud` unless the token was issued to it (the shipped realm adds the `mcp-gateway` audience, not the gateway client's id); otherwise Keycloak answers `access_denied` ("Client is not within the token audience"). And the target audience must be available to the gateway client: the `audience` parameter only narrows `aud` and cannot add to it, otherwise Keycloak answers `invalid_request` ("Requested audience not available"). One way that keeps the target out of the users' ingress tokens is an *optional* client scope on the gateway client, named exactly like the target client and carrying an audience mapper for it, requested per server through `egress_oauth.scopes` (registration accepts a scope named like the target); an audience mapper on one of the gateway client's *default* scopes would instead put the target audience into every token issued to that client, including the ingress tokens. Standard exchange then filters `aud` down to the requested audience. This path is derived from Keycloak's documentation and source; the live check covered legacy exchange only.
  - **Or, with legacy exchange,** replace `basic` on the target client with a copy that keeps its `sub`, `auth_time` and `groups` mappers and drops only the `mcp-gateway` audience mapper. Removing `basic` outright also removes `sub`, and the gateway refuses an exchanged token without it.

#### Keycloak token-exchange behavior by version

The comments in `auth_server/egress_obo.py` point here for the Keycloak version differences behind their choices. Keycloak has two token-exchange implementations, and the same request can reach either. Legacy exchange (V1, the `token-exchange` feature) is the only one up to 26.1 and remains a preview on 26.2+. Standard exchange (V2, 26.2+) is on by default, but it serves a request only when the requesting client's *Standard token exchange* switch is on. Otherwise the request falls back to legacy exchange, if that feature is enabled.

| Behavior | Legacy exchange (V1) | Standard exchange (V2, 26.2+) |
|----------|----------------------|-------------------------------|
| Default `requested_token_type` | `refresh_token`, which is why the gateway pins `access_token` | `access_token` |
| Default client scopes when `scope` is omitted | The `audience` client's default scopes and protocol mappers | The gateway client's default scopes, with `aud` filtered down to the requested audience |
| Effect of `audience` | Adds the requested audience to whatever the scopes provide | Only narrows `aud`; it cannot add an audience the scopes lack |
| Permission the exchange needs | The token-exchange permission on the target client, which needs the `admin-fine-grained-authz` feature (checked in the 25.0.6 source; version 1 on 26.2+) | The gateway client inside the subject token's `aud` |

The gateway maps Keycloak's token-exchange error codes as follows:

| Error code | When Keycloak sends it | Gateway mapping |
|------------|------------------------|-----------------|
| `invalid_token` | Expired or unusable subject token, up to 25.x | Re-auth required |
| `invalid_request` | Expired subject token (legacy exchange from 26.0, and standard exchange); the gateway client's *Standard token exchange* switch off while legacy exchange is disabled; an audience standard exchange cannot place | Generic exchange failure. The auth-server logs the sanitized `error_description`, which is the only way to tell the cases apart |
| `access_denied` | The exchange is not permitted under the permission model above | Configuration error; the log names both remedies |
| `unsupported_grant_type` | The token-exchange grant is not enabled (before 26.2, `KC_FEATURES` lacks `token-exchange`; on 26.2+, standard exchange is switched off too) | Configuration error |
| `invalid_grant` | Keycloak does not send it for token exchange | Re-auth required (shared with Entra) |

Entra uses `access_denied` and `unsupported_grant_type` for different situations, so those two keep the generic exchange-failure mapping on the Entra path.

#### Generic OIDC provider as the OBO identity provider

With `AUTH_PROVIDER=oidc` the gateway sends an RFC 8693 request to the token endpoint from the IdP's discovery document: `subject_token` is the user's ingress token, `subject_token_type` and `requested_token_type` are `…:access_token`, and the target goes in `resource` (RFC 8707) when `target_audience` is an https URL, or in `audience` when it is a bare identifier. `scope` is sent only when the server entry configures scopes; plain scope names are accepted at registration because the target travels in `resource` or `audience`. The gateway authenticates with `client_secret_basic` or `client_secret_post`, whichever discovery lists (basic first, and basic when the list is absent). Nothing is sent if neither is listed.

Nothing about a generic IdP guarantees how it narrows `aud`, so the returned token gets the same check as Keycloak's: JWKS signature with the configured algorithm allowlist, exact issuer, expiry, target audience, `sub` equal to the subject token's, and no audience from `OIDC_ALLOWED_AUDIENCES`. At registration, an https target must have no query, fragment or user info, must not be the registry URL or one of `OIDC_ALLOWED_AUDIENCES`, and is still subject to the first-party floor and `EGRESS_OBO_ALLOWED_AUDIENCES`. The token endpoint and JWKS URL go through `CREDENTIALED_OAUTH_PROFILE`, so the Keycloak prerequisites on TLS and `EGRESS_OAUTH_TRUSTED_IDP_HOSTS` apply to a private-address IdP as well. Setup: [docs/idp/oidc.md](../idp/oidc.md#token-exchange-for-mcp-servers-obo_exchange).

### `vault-pat` (PAT) — implemented

`egress_auth_mode = "pat"`. For backends that only accept a static Personal Access Token / API key, each user submits their own PAT out of band on the **Connected Accounts** page; the gateway stores it in the same vault (keyed by the same `(auth_method, user_id, provider, server_path)` 4-tuple) and injects it on egress, skipping the OAuth dance. Same "token never on the laptop" property as 3LO.

Key properties:

- **Write-only secret.** The PAT is stored, never returned or logged; status endpoints report presence + expiry only.
- **Mandatory bounded lifetime.** The submit takes `ttl_value` + `ttl_unit` (minutes/hours/days, capped at 30 days) — there is no "never expires". Expiry is re-checked at vend, so a stale PAT is a miss (fail-closed).
- **Header inherited from backend auth.** The PAT is injected into the SAME header the server's Backend Authentication uses (`bearer` → `Authorization: Bearer <PAT>`; `api_key` → the configured header with a bare token; default `Authorization: Bearer`). The operator configures the header once, in Backend Authentication — there is no separate egress header config.
- **Per-user identity, admin gated.** `sub` comes from the verified ingress identity; only an admin may seed a PAT for another user, and an on-behalf write must also state the target's ingress `auth_method` (the vault partition the target vends from), failing closed otherwise.
- **CSRF-protected mutations.** Submit (PUT) and delete (DELETE) require CSRF; status (GET) does not. The vend path re-checks the bound upstream against the registered set and strips any client-supplied copy of the inject header, so only the gateway-injected value reaches the upstream.
- **Miss is terminal.** Unlike 3LO there is no interactive flow to offer; a miss (never submitted or expired) returns an actionable "submit a PAT on Connected Accounts" tool result rather than looping.

Endpoints: `PUT`/`GET`/`DELETE /servers/{path}/egress-pat` (registry). Vend: a `pat` branch in `/internal/egress-token` placed before `oauth_user` so a PAT server (stored with `client_id=None`) never routes through the OAuth refresh path.

### static upstream auth headers (generic proxy) — implemented

The replacement for "I did the auth out of band and just want the gateway to present a fixed token to this upstream" where the credential is not derivable from a server's backend-auth scheme. Unlike the per-user vault modes above, these are **operator-scoped**: the operator specifies one or more static header **name(s) + value(s)** on a proxied entity (via a plaintext `custom_headers` list on create/update), and the same fixed value is presented for every caller. It applies to entities served through the **generic proxy** (`a2a_agent` / `skill` / custom types), not to the legacy MCP hop.

Guards (fail-closed at every layer):

- **Encrypted at rest, never surfaced.** Values are stored as `{name, value_encrypted}` with a `SECRET_KEY`-derived Fernet (`registry/utils/credential_encryption.py`) — a mechanism **independent of the per-user egress vault** used by 3LO/PAT. The plaintext values are NEVER serialized to API consumers, rendered into nginx, or logged; reads expose only `custom_header_names` / `custom_header_overridable_names`.
- **Reserved-name denylist.** A custom header whose lowercased name is in `RESERVED_CUSTOM_HEADER_NAMES` (`registry/constants.py`) is rejected at registration and stripped at the hop as a backstop for any bypass-written document. This blocks hop-by-hop/framing headers, ingress credentials (`cookie`, `x-authorization`, `proxy-authorization`), and the gateway-internal identity/routing/signed-token family (`x-user`, `x-internal-token*`, `x-generic-*`, `x-resolved-*`, …) so a registrant can never cause the gateway's own identity or signed token to be forwarded to a registrant-controlled backend. `Authorization` is the sole reserved name permitted (its fixed operator form is validated, and its bearer is additionally guarded by the equal-token check — see caller passthrough below).
- **Vended over an internal listener, service-token gated.** At request time the generic hop fetches the decrypted headers from the registry's internal vend endpoint `/internal/generic-upstream-headers` (reached over the dedicated internal nginx listener on port 8091 at `/_egress_internal/generic-upstream-headers`), authenticated by a fresh internal service token (`validate_internal_auth`). The plaintext values leave the registry ONLY over this internal, service-token-gated hop.
- **Vend-time canonical-URL cross-check.** The vend re-verifies the forwarded `X-Internal-Token-Generic` and takes the entity identity and pinned upstream from the **signed claims, not the request body**. The token's `upstream_url` is cross-checked against the entity's registered effective target on the **full canonical URL** (`normalize_url_identity`: scheme, host, effective port, path, and query — not just origin), so credentials registered for `/v1` or one tenant query are never vended to `/v2` or another tenant on the same host, and a forged upstream marker cannot cause headers to be vended for an attacker-chosen host.
- **Fail-closed vend.** Missing, inactive, targetless, federated, mismatched, or undecryptable entities return a non-2xx; an empty 200 is reserved for a live entity that genuinely has no configured credential headers. Credential headers additionally require an **HTTPS** target (checked on storage presence, before decryption). A `None` result at the hop is fatal — the request is refused rather than forwarded unauthenticated.
- **Repoint clears the credential.** An update that repoints the entity's target (`clear_upstream_headers_on_repoint`) clears the stored encrypted headers so a credential minted for one destination cannot follow the route to a new one.

Fields live on `ProxyableMixin` (`custom_headers_encrypted`, `custom_header_names`, `custom_header_overridable_names`, `custom_headers_updated_at`). Vend: `vend_generic_upstream_headers` in `registry/api/egress_auth_routes.py`; injection: `_fetch_generic_upstream_headers` + `_merge_generic_upstream_headers` in `auth_server/server.py`.

### Caller header passthrough (the second ingress exception)

The static-header model above is the *fixed operator credential* case. Each registered header may instead be marked **`overridable`**, which is the second sanctioned exception to "client auth headers are ingress-only" (see the First principle). An `overridable` header name is the granular unit of caller passthrough on the generic hop, and each name can be in one of three shapes:

- **Fixed operator credential** — registered, NOT overridable. The stored value is authoritative and overwrites any caller copy of that name.
- **Operator default the caller may override** — registered AND overridable, with a stored encrypted value. The operator default is injected unless the caller supplies the same-named header, in which case the caller's value wins.
- **Caller-only slot** — registered AND overridable, with NO stored value. Nothing is injected by default; the header is forwarded only if the caller sends it.

On egress `_merge_generic_upstream_headers` re-admits a caller-supplied header **only if its name is in the entity's vended `overridable_names` allowlist** (`custom_header_overridable_names`); every other caller header outside the small protocol baseline (`_FORWARDED_GENERIC_REQUEST_HEADERS`: `accept`, `content-type`, `range`, conditional headers, …) is dropped. The allowlist is names-only — it never carries a value — and reserved names still cannot appear in it.

**The Authorization slot and its equal-token guard.** An operator may opt an `Authorization` passthrough slot in (the one reserved name allowed). Because the gateway credential itself is a bearer, this slot is guarded by `_assert_generic_authorization_not_gateway_cred`, the generic-hop parity of the A2A equal-token check: it 401s if the outbound `Authorization` equals the caller's gateway credential (compared by bearer VALUE, so a duplicate differing only by scheme/whitespace is caught). The caller therefore MUST send the **gateway credential in `X-Authorization`** (ingress auth) and the **backend token in `Authorization`** (the passthrough value). If both carry the same bearer the request is refused, fail-closed, so a caller can never make the gateway forward its own gateway credential to a registrant-controlled backend where it could be replayed against the gateway.

---

## References

- [Per-User Egress Credential Vault](../egress-credential-vault.md) — operational guide
- [Registering third-party MCP servers (FAQ)](../faq/registering-third-party-mcp-servers.md)
- [Internal-hop authentication](internal-hop-authentication.md) — the signed `X-Internal-Token` this relies on
- Code: `registry/egress_auth/`, `registry/secrets/`, `registry/api/egress_auth_routes.py`, `auth_server/server.py`
